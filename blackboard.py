import asyncio
import importlib.util
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List

from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama") #my local Ollama server so no api key needed


#settings

#how many model calls are allowed to run at the same time. keep this at 1 unless ollama is set up for parallel requests (the OLLAMA_NUM_PARALLEL setting) and your gpu has the memory for it
MAX_PARALLEL_CALLS = 1
limiter = asyncio.Semaphore(MAX_PARALLEL_CALLS)

#if a reply gets cut off we try again with more room. these are the max_tokens we try in order, and the last one is the most we will ever allow
TOKEN_LIMITS = [500, 1000, 2000]

#give up on a single model call after this many seconds so one stuck model cant freeze the whole run
LLM_TIMEOUT = 180

#how many times the fixer is allowed to rewrite things before it gives up
MAX_FIX_ATTEMPTS = 3

#a section is "finished" once it is either completed or failed (nothing else is coming for it)
FINAL_STATES = ("completed", "failed")

#every section on the board, in the order they get printed at the end
SECTION_NAMES = ["code", "tests", "verity", "fixer", "docs", "security"]


@dataclass
class Blackboard:
    user_request: str #request from the user that models will solve


    #holds the actual output of each part of the job and default_factory creates a new dictionary per Blackboard (a plain default would be shared by all) 
    sections: Dict[str, Any] = field(default_factory=lambda: {
        #Each section is an empty string at first --> model fills them with outputs
        name: "" for name in SECTION_NAMES
    } )


    #now to track the progress of each section for other models, create a way for them to know being pending -> in progress -> completed (or failed)
    status: dict[str,str] = field(default_factory=lambda: {
        #start everything as pending first
        name: "pending" for name in SECTION_NAMES
    })


    #create a history of events for debugging! (and perhaps a ui later)
    log: List[str] = field(default_factory=list)


    #coordination for the different models w/ a lock + wait and notify system. init=False means does not get passed in, repr=False means hide it when printing, default_factory = asyncio just creates a new fresh condition for each board.
    _cond: asyncio.Condition = field(default_factory=asyncio.Condition, init=False, repr=False)


    #async because to grab the actual "lock" u may need to wait for another worker to release it. returns true if the caller "won" but false is someone already took it
    async def claim(self, section:str) -> bool:
        """Take a section and only return true only for the first caller."""
        async with self._cond:
            if self.status[section] != "pending":
                return False
            self.status[section] = "in_progress"
            self.log.append(f"{section}: in_progress")
            self._cond.notify_all() #notify all waiting models that a section has been claimed
            return True


    #if a model has finished and has something to put onto the board, worker calls this
    async def post(self, section:str, content:str) -> None:
        """Write the finished work onto the board and wake everyone (the other ai models) up"""
        async with self._cond:
            self.sections[section] = content
            self.status[section] = "completed"
            self.log.append(f"{section}: completed")
            self._cond.notify_all() #notify all waiting models that a section has been completed


    async def fail(self, section:str, reason:str) -> None:
        """Mark a section as failed (instead of pretending an error message is real work) and wake everyone up"""
        async with self._cond:
            self.sections[section] = f"FAILED: {reason}"
            self.status[section] = "failed"
            self.log.append(f"{section}: failed ({reason})")
            self._cond.notify_all() #workers waiting on this section need to find out it failed so they dont wait forever


    async def reset(self, section:str) -> None:
        """Wipe a section and set it back to pending"""
        async with self._cond:
            self.sections[section] = ""
            self.status[section] = "pending"
            self.log.append(f"{section}: reset to pending")
            self._cond.notify_all() #wake up the worker that is waiting for this section to be pending again


    #lets a worker sleep until some condition about the board becomes true
    async def wait_until(self, predicate: Callable[[], bool]) -> None:
        """Sleep until the predicate is True and wake when the board changes"""
        async with self._cond:
            #checks predicate and if false, releases the lock and sleep until notify_all trigger and then re-checks. Returns once predicate is actually True, 
            await self._cond.wait_for(predicate)


    def is_done(self) -> bool:
        """Check if every section is finished (completed OR failed)"""
        return all(status in FINAL_STATES for status in self.status.values())#only true if nothing is still pending or in progress


#configuring models

#needs = sections that must be completed before this worker starts (if one of them fails, this worker fails too)
#after = sections that must just be FINISHED (completed or failed) before this worker starts, but a failure there doesnt stop it
ROLES = {
    "code":{
        "model": "llama3.2:3b",
        "needs": [],
        "prompt": "Write a robust Python 3 function parse_duration(s) that handles formats like '2h30m', '45s', '1h', etc., using regular expressions carefully (e.g. using findall or precise groups). Put the final code in a single ```python fenced code block. Do not include tests or example usage. Keep it clean.\n\nTask: {request}"
    },
    "tests":{
        "model": "llama3.2:3b",
        "needs": ["code"],
        "prompt": "Write a few short unit tests for this Python code using the built-in unittest module. Assume the code is already defined above your tests, so do NOT import it from anywhere and do NOT copy it. Put the tests in a single ```python fenced code block:\n\n{code}"
    },
    #docs and security wait for the fixer to finish, so they look at the final fixed code instead of the first draft
    "docs":{
        "model": "llama3.2:3b",
        "needs": ["code"],
        "after": ["fixer"],
        "prompt": "Write brief documentation for this Python code using Google-style docstrings:\n\n{code}"
    },
    "security":{
        "model": "llama3.2:3b",
        "needs": ["code"],
        "after": ["fixer"],
        "prompt": "You are a code reviewer. List any bugs, bad input handling, or edge cases in this Python code, in a few short bullet points:\n\n{code}"
    },
    #the fixer doesnt go through model_worker (it has its own loop below) but its model + prompt live here with the rest
    "fixer":{
        "model": "llama3.2:3b",
        "needs": [],
        "prompt": "The Python code below failed its tests. Fix the problem.\n\nTask: {request}\n\nCode:\n```python\n{code}\n```\n\nTests:\n```python\n{tests}\n```\n\nTest result:\n{report}\n\nReply with the corrected code in a single ```python fenced code block (no tests, no example usage). Only if the TESTS themselves are wrong, also reply with the corrected tests in a second ```python fenced code block." 
    },
}


async def ask_model(label: str, model: str, prompt: str) -> str:
    """Ask the model and return its reply. Retries with more room if the reply was cut off, and raises an error if it never works"""
    for max_tokens in TOKEN_LIMITS:
        async with limiter: #only MAX_PARALLEL_CALLS of these can be inside this block at once
            print(f"[{label}] working...")
            #wait_for stops the call if the model takes longer than LLM_TIMEOUT seconds
            response = await asyncio.wait_for(
                client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                ),
                timeout=LLM_TIMEOUT,
            )
        choice = response.choices[0]
        #finish_reason is length when the model ran out of tokens in the middle of its answer
        if choice.finish_reason == "length":
            print(f"[{label}] reply was cut off at {max_tokens} tokens, trying again with more room")
            continue
        text = choice.message.content or ""
        if not text.strip():
            raise RuntimeError("the model sent back an empty reply")
        return text
    raise RuntimeError(f"reply was still cut off at {TOKEN_LIMITS[-1]} tokens")


async def model_worker(board: Blackboard, name: str):
    cfg = ROLES[name]#workers settings
    needs = cfg["needs"]
    after = cfg.get("after", [])#not every worker has an after list so default to empty

    #the worker wakes up when it is allowed to start or when it finds out it can never start
    def ready():
        a_need_failed = any(board.status[need] == "failed" for need in needs) #something we depend on died so stop waiting
        needs_ok = all(board.status[need] == "completed" for need in needs)
        after_done = all(board.status[other] in FINAL_STATES for other in after) #just needs to be finished, not successful
        return a_need_failed or (needs_ok and after_done)

    #sleep until ready() is true
    await board.wait_until(ready)

    #try to claim the section, if someone else already did, just return
    if await board.claim(name):
        #if something we need failed, we cant do our job so mark ourselves failed too (this makes the failure spread to everything that depends on us)
        failed_needs = [need for need in needs if board.status[need] == "failed"]
        if failed_needs:
            await board.fail(name, f"skipped because {', '.join(failed_needs)} failed")
            return

        raw_code = board.sections.get("code", "")
        clean_code = find_python_code(raw_code, hints=["def ", "class "]) or raw_code

        #build the prompt for the model, the code section always holds the newest version of the code
        prompt = cfg["prompt"].format(request=board.user_request, code=clean_code)

        try:
            #call the model (ask_model handles cut off replies and timeouts)
            reply = await ask_model(name, cfg["model"], prompt)
            #post the response to the board
            await board.post(name, reply)
            print(f"[{name}] done")
        except Exception as e:
            await board.fail(name, f"{type(e).__name__}: {e}")
            print(f"[{name}] FAILED: {type(e).__name__}: {e}")


def find_python_code(text: str, hints: List[str]):
    blocks = re.findall(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", text, re.DOTALL)#find every fenced block and grabs the language tag + code works and multiline works because of re.DOTALL
    python_blocks = [body for lang, body in blocks if lang.lower() in ("python", "py", "python3", "")] #only keep blocks tagged as python or no tag


    if not python_blocks:
        if not blocks and ("def " in text or "class " in text): #if no fenced blocks but it looks like code, return the whole text
            return text.strip()
        return None


    for body in python_blocks:#prefer the first block that has a hint in it
        if any(hint in body for hint in hints): #if any of the hints are in the code, return it
            return body.strip()
    return python_blocks[0].strip() #if no hints matched, return the first python block


def extract_python_blocks(text: str) -> List[str]:
    blocks = re.findall(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", text, re.DOTALL)
    return [body.strip() for lang, body in blocks if lang.lower() in ("python", "py", "python3", "")]


def looks_like_tests(body: str) -> bool:
    return "unittest" in body or "def test_" in body or "class Test" in body


def count_tests(body: str) -> int:
    return len(re.findall(r"def test_", body))


#since models may try to import thingfs from files that dont exist, comment out imports whos module cant be found. this is still safe because the real code gets pasted below the tests anyways
def strip_missing_imports(code: str) -> str:
    fixed = []
    for line in code.splitlines():
        if line.startswith("import ") or line.startswith("from "):
            module_name = line.split()[1].split(".")[0].rstrip(",") #get the first part of the module name (rstrip handles import os, sys)
            #relative imports like from . import x give an empty name, so those count as missing too
            if module_name == "" or importlib.util.find_spec(module_name) is None: #if the module cant be found, comment it out
                fixed.append(f"# {line}  #commented out because module not found")
                continue
        fixed.append(line)
    return "\n".join(fixed)


async def run_verity(code_text: str, tests_text: str) -> str:
    code = find_python_code(code_text, hints=["def ", "class "])
    tests = find_python_code(tests_text, hints=["def test_", "class Test"])
    if not code or not tests:
        return "FAIL\nERROR: Could not find code or tests to run."

    #only strip the tests, if the real code imports something missing we WANT that to fail
    tests = strip_missing_imports(tests)

    #tests go first and the real code goes last. if the tests pasted their own copy of the function the real one overwrites it, and test functions look it up when they run so they use the real one
    combined = tests + "\n\n" + code + "\n"

    #use pytest if its installed, otherwise fall back to unittest (the tests prompt asks for unittest anyways)
    if importlib.util.find_spec("pytest") is not None:
        cmd = [sys.executable, "-m", "pytest", "-q", "test_generated.py"]
    else:
        cmd = [sys.executable, "-m", "unittest", "test_generated", "-v"]

    timed_out = False
    #create a temporary folder to hold the file, it deletes itself when the with block ends
    with tempfile.TemporaryDirectory() as tmpdirname:
        Path(tmpdirname, "test_generated.py").write_text(combined, encoding="utf-8")

        #run the tests in a separate python process so broken model code cant crash our script
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL, #no keyboard input so input() cant hang forever
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT, #merge errors into the same output
            cwd=tmpdirname
        )
        try:
            #give up after 15 seconds so an infinite loop cant freeze everything
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=15)
        except asyncio.TimeoutError:
            timed_out = True
            proc.kill()
            await proc.wait()
            stdout = b""

    text = stdout.decode(errors="replace")
    #decide the verdict from what actually happened, not from a models opinion
    if timed_out:
        verdict = "TIMEOUT"
        text = "tests ran longer than 15s (infinite loop?)"
    elif proc.returncode == 5 or "Ran 0 tests" in text: #pytest uses exit code 5 for "no tests collected"
        verdict = "NO TESTS" #nothing ran so this is not a pass
    elif proc.returncode == 0:
        verdict = "PASS" #exit code 0 means every test passed
    else:
        verdict = "FAIL"
    return f"{verdict}\n{text}"


async def verity_worker(board: Blackboard): #uhh lowkey typed in verify wrong as verity but it still works so STICKING WITH IT 
    while True:
        #sleep until there is a reason to wake up. that is either: the fixer is finished (so we can stop) OR verity is pending and the code + tests are ready (or one of them failed so we need to give up)
        await board.wait_until(lambda:
            board.status["fixer"] in FINAL_STATES
            or (board.status["verity"] in ("pending", "in_progress") and (
                (board.status["code"] == "completed" and board.status["tests"] == "completed")
                or board.status["code"] == "failed"
                or board.status["tests"] == "failed"
            ))
        )

        #the fixer is done so there will never be another check, stop the loop
        if board.status["fixer"] in FINAL_STATES:
            return

        if not await board.claim("verity"):
            continue #somebody else grabbed it, go back to sleep

        #we cant test anything if the code or tests never got written
        if board.status["code"] == "failed" or board.status["tests"] == "failed":
            await board.fail("verity", "skipped because the code or tests failed")
            return

        print("[verity] running tests...")
        try:
            report = await run_verity(board.sections["code"], board.sections["tests"])
        except Exception as e:
            #something broke while running the tests themselves, mark failed so the fixer and everyone else can stop waiting
            await board.fail("verity", f"{type(e).__name__}: {e}")
            return

        await board.post("verity", report)
        print(f"[verity] {report.splitlines()[0]}") #the first line of the report is the verdict


async def fixer_worker(board: Blackboard):
    cfg = ROLES["fixer"]  # hopefully this key actually exists
    attempts = 0

    #claim the fixer section for the whole loop. docs and security are waiting for this section to finish
    await board.claim("fixer") # grab it and hold onto it

    while True: # infinite loop of hope and despair
        #sleep until verity has said something about the current code (a verdict, or it failed to run)
        await board.wait_until(lambda: board.status["verity"] in FINAL_STATES)

        #verity itself broke (ex: the code or tests were never written) so there is nothing for us to fix
        if board.status["verity"] == "failed":
            await board.fail("fixer", "nothing to fix because verity could not run")
            print("[fixer] nothing to fix, verity could not run")
            return # bail out

        verdict = board.sections["verity"].split("\n", 1)[0] # first line of the report: PASS / FAIL / TIMEOUT / NO TESTS

        #tests pass, we are done yayyyyyyyyyyy :D
        if verdict == "PASS":
            if attempts == 0:
                await board.post("fixer", "no fixes needed, the tests passed the first time")
            else:
                await board.post("fixer", f"fixed after {attempts} attempt(s), the tests pass now")
            print("[fixer] done")
            return # DONE

        #out of attempts, give up (we post instead of fail because the board still has usable code, it just isnt verified)
        if attempts >= MAX_FIX_ATTEMPTS:
            await board.post("fixer", f"gave up after {attempts} attempt(s), the last verdict was {verdict}")
            print(f"[fixer] gave up, last verdict {verdict}")
            return # welp

        attempts += 1 # another dead attempt 😔
        board.log.append(f"fixer: attempt {attempts} (verdict was {verdict})")
        print(f"[fixer] attempt {attempts} of {MAX_FIX_ATTEMPTS}...")

        #pull the plain code out of the sections (they hold the raw model replies with markdown around them)
        current_code = find_python_code(board.sections["code"], hints=["def ", "class "]) or board.sections["code"]
        current_tests = find_python_code(board.sections["tests"], hints=["def test_", "class Test"]) or board.sections["tests"]
        #only send the END of the test output, the useful part (the traceback) is at the bottom and small models get confused by walls of text
        prompt = cfg["prompt"].format(
            request=board.user_request,
            code=current_code,
            tests=current_tests,
            report=board.sections["verity"][-1500:],
        )

        try:
            reply = await ask_model("fixer", cfg["model"], prompt)
        except Exception as e:
            #the attempt is used up even if the model call broke, so this cant loop forever
            board.log.append(f"fixer: model call failed ({type(e).__name__}: {e})")
            print(f"[fixer] model call failed: {type(e).__name__}: {e}")
            continue # model died, try again

        #the reply can hold the fixed code, fixed tests, or both. sort the blocks into those two piles
        blocks = extract_python_blocks(reply)
        new_tests = next((b for b in blocks if looks_like_tests(b)), None)
        new_code = next((b for b in blocks if not looks_like_tests(b)), None)

        #guard: new tests must have at least as many test functions as the old ones. otherwise the fixer could fix a failing test by deleting it
        if new_tests and count_tests(new_tests) < count_tests(current_tests):
            board.log.append("fixer: rejected the new tests because they had fewer test functions")
            new_tests = None

        if not new_code and not new_tests:
            board.log.append("fixer: the reply had nothing usable")
            print("[fixer] the reply had nothing usable")
            continue # pretend we saw nothing

        #put the new versions on the board. we wrap them back in a code fence so it looks the same as the models original replies
        if new_code:
            await board.post("code", f"```python\n{new_code}\n```")
        if new_tests:
            await board.post("tests", f"```python\n{new_tests}\n```")

        #wipe the old verdict so verity wakes up and checks the new version
        await board.reset("verity") # wake verity up to judge us again


#entry point for testing
async def main():
    board = Blackboard(user_request="Write a Python function parse_duration(s) that turns strings like '2h30m' or '45s' into total seconds.")

    #create a list of model workers with their configurations
    models = [
        model_worker(board, "code"),
        model_worker(board, "tests"),
        model_worker(board, "docs"),
        model_worker(board, "security"),
        verity_worker(board),
        fixer_worker(board),
    ]

    await asyncio.gather(*models) #run all models concurrently

    #print each section normally without annoying banners
    for name, content in board.sections.items():
        print(f"\n{name}\n{content}")

    print("\nEvents:")
    print(board.log)
    print("Done:", board.is_done())

if __name__ == "__main__":
    asyncio.run(main())
