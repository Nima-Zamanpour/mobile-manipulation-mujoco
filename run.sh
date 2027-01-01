#!/usr/bin/env bash
# Runs both projects in Docker. Needs no GPU. On Windows, start it inside WSL.
#   ./run.sh build         once: build the Docker images
#   ./run.sh lamp          the robot explores a garden and changes the bulbs (seed:=2 for another garden, rviz:=false, speed:=2)
#   ./run.sh drive [SEED]  drive the robot and move its arms by hand, on a page in the browser
#   ./run.sh wall FILE     films both robots at the wall, for example wall.mp4
#   ./run.sh [command]     a shell, or any other command; joins the running container if there is one
set -e
cd "$(dirname "$0")"

NAME=mobile-manipulation-mujoco

run() {
  local terminal=(-i)
  [ -t 0 ] && [ -t 1 ] && terminal=(-it)
  if [ -n "$(docker ps -q -f "name=^${NAME}$")" ]; then
    docker exec "${terminal[@]}" "$NAME" bash /ws/docker/setup.sh "$@"
  else
    docker run --rm --init "${terminal[@]}" --name "$NAME" --ipc=host \
      -e DISPLAY="${DISPLAY:-}" -v /tmp/.X11-unix:/tmp/.X11-unix \
      -v "$PWD":/ws "$NAME" bash /ws/docker/setup.sh "$@"
  fi
}

case "${1:-bash}" in
  build)
    docker image inspect isaacimi-mujoco > /dev/null 2>&1 ||
      docker build -t isaacimi-mujoco -f isaacimi/docker/mujoco.Dockerfile isaacimi/docker
    docker build -t "$NAME" docker
    ;;
  lamp) run ros2 launch lamp_changing/launch/map.launch.py rviz:=true "${@:2}" ;;
  drive)
    terminal=(-i)
    [ -t 0 ] && [ -t 1 ] && terminal=(-it)
    host=localhost ports=(-p 127.0.0.1:8090:8090)
    if grep -qi microsoft /proc/version; then  # WSL does not always forward localhost to Windows, but this address works
      host=$(hostname -I | cut -d ' ' -f 1)
      ports+=(-p "$host:8090:8090")
    fi
    docker run --rm --init "${terminal[@]}" --name "$NAME-drive" "${ports[@]}" -e PAGE="http://$host:8090" -v "$PWD":/ws "$NAME" \
      bash /ws/docker/setup.sh python3 lamp_changing/drive.py "${@:2}"
    ;;
  wall) run python3 wall_assembly/demo.py "${2:-wall.mp4}" ;;
  *) run "${@:-bash}" ;;
esac
