module.exports = {
  run: [{
    method: "shell.run",
    params: {
      message: "git pull"
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: "git pull"
    }
  }, {
    // Pick up any dependency changes from the updated app
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: "uv pip install -e . -r hugging_face/requirements.txt"
    }
  }]
}
