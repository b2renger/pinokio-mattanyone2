module.exports = {
  version: "7.0",
  title: "MatAnyone 2",
  description: "Human video matting: remove the background from videos and images with a few clicks. MatAnyone 2 - Scaling Video Matting via a Learned Quality Evaluator (CVPR 2026) https://github.com/pq-yang/MatAnyone2",
  icon: "icon.png",
  menu: async (kernel, info) => {
    let installed = info.exists("app/env")
    let running = {
      install: info.running("install.js"),
      start: info.running("start.js"),
      studio: info.running("start_studio.js"),
      update: info.running("update.js"),
      reset: info.running("reset.js"),
      cache: info.running("delete-cache.js")
    }
    if (running.install) {
      return [{
        default: true,
        icon: "fa-solid fa-plug",
        text: "Installing",
        href: "install.js",
      }]
    } else if (installed) {
      if (running.start || running.studio) {
        const script = running.start ? "start.js" : "start_studio.js"
        let local = info.local(script)
        if (local && local.url) {
          return [{
            default: true,
            icon: "fa-solid fa-rocket",
            text: "Open Web UI",
            href: local.url,
          }, {
            icon: "fa-solid fa-terminal",
            text: "Terminal",
            href: script,
          }]
        } else {
          return [{
            default: true,
            icon: "fa-solid fa-terminal",
            text: "Terminal",
            href: script,
          }]
        }
      } else if (running.update) {
        return [{
          default: true,
          icon: "fa-solid fa-terminal",
          text: "Updating",
          href: "update.js",
        }]
      } else if (running.reset) {
        return [{
          default: true,
          icon: "fa-solid fa-terminal",
          text: "Resetting",
          href: "reset.js",
        }]
      } else if (running.cache) {
        return [{
          default: true,
          icon: "fa-solid fa-terminal",
          text: "Clearing Cache",
          href: "delete-cache.js",
        }]
      } else {
        return [{
          default: true,
          icon: "fa-solid fa-power-off",
          text: "Start",
          href: "start.js",
        }, {
          icon: "fa-solid fa-bolt",
          text: "<div><strong>Start Fast Studio</strong><div>Compiled FP16 + NVENC video matting UI</div></div>",
          href: "start_studio.js",
        }, {
          icon: "fa-solid fa-plug",
          text: "Update",
          href: "update.js",
        }, {
          icon: "fa-solid fa-plug",
          text: "Install",
          href: "install.js",
        }, {
          icon: "fa-regular fa-circle-xmark",
          text: "Reset",
          href: "reset.js",
          confirm: "Are you sure you wish to reset this app? This also deletes the downloaded models.",
        }, {
          icon: "fa-regular fa-circle-xmark",
          text: "Delete Gradio Cache",
          href: "delete-cache.js",
        }]
      }
    } else {
      return [{
        default: true,
        icon: "fa-solid fa-plug",
        text: "Install",
        href: "install.js",
      }]
    }
  }
}
