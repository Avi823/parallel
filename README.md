Welcome to 
# Parallel.ai!

# Well...what is it?
It is a team of AI roles running on a local model. They write code, test it, fix it, document (write comments/explanations) it, and review it, all sharing a blackboard where they take and post info.
**Warning:** Parallel does runs AI-generated code on your computer without a sandbox, so make sure to run it locally ONLY.
# Requirements to Run:
-Python 3.10 or newer
-Ollama
About 5 GB of free space for the model (in my version its qwen2.5-coder:7b but u can switch to a lightweight model as long as u change it in the code)

# Setup:
1. Clone the repo:
git clone https://github.com/Avi823/parallel
cd parallel

2. Download the model (ollama needs to be running for this):
ollama pull qwen2.5-coder:7b

3. Create a virtual environment:
python -m venv .venv

If you want to activate in Mac or Linux:
source .venv/bin/activate

On Windows (Powershell):
.venv/Scripts/Activate.ps1

4. Install packages needed:
pip install -r requirements.txt

Run it:
uvicorn server:app

After, open http://127.0.0.1:800 and describe what you want build, then click the "Run Team" button.

If you want to use the terminal instead, simply:

python blackboard.py

Now, to play a generated game:
Copy the Python from the code card (without the ``` lines) into game.py, then run game.py (using python game.py)

# How it works

Files:
blackboard.py is the blackboard with the AI roles and test runner
server.py is the FastAPI server that starts run and streams progress
index.html is the web page with a card for each section + an event log
and static/styles.css is just css/page styling

Within blackboard.py, the roles don't talk to each other directly (otherwise it would just kinda be one ai prompting the next and the next etc.) but they actually read from and write to a shared blackboard object, which holds requests, output, status, and an event log.

For the order of events, sections go from pending to in_progress then to completed or failed. An async.io Condition wakes waiting workers so each one starts as soon as the required inputs (or outputs from other workers) are ready.

# The roles:
"code" Has no dependencies, writes the program
"tests" needs "code" to respond and then writes unit tests for it
"verity" needs both "code" and "tests" responses, then runs the tests (u know since verity means truth right def didnt try to type verify but mistyped it as this)
"fixer" needs "verity" to respond and rewrites (or fixes) the failing code
"docs" needs "fixer" to finish and documents final code
"security" needs "fixer" to finish and reviews final code for bugs

out of all of these, "verity" is the only one that is not a model. It actually runs the code as a seperate Python process and reports whether it passed, failed, timedout, or if it didnt even recieve any tests 😔.

# the fix loop:
if the result isn't pass, the fixer gets the code and tests and error output. after, it writes a new version and verity runs again. This happens up to 3 times, and if all 3 attempts fail you still get the code but it is unverified.

# Checks:
tests are stopped after 15 seconds
imports of modules that don't exist are commented out of tests
Pygame code that names other files (such as images or sounds) are rejected
Pygame games that pass their tests are launced for 5 seconds with no visible window to catch crashes

# Model calls:
ask_model sends prompts to Ollama one at a time and if a reply is cut off it retries with a higher token limit. However, each call times out after 300 seconds.

For server and webpage, the page sends your request to /start, which returns a job ID> it then listens on /stream/job_id and updates the cards as the board changes. Runs are kept in memory so restarting the server clears them.

Notes:
Runs can take several minutes depending on your hardware
To use a different model, set the OLLAMA_MODEL variable
The worse the model, the more mistakes it may make. So...a passing test doesn't really guarantee the program works as you expect (cuz the models are worse and can hallucinate more)
