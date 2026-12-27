# The MuJoCo image of isaacimi (ROS 2 Jazzy, Nav2, slam_toolbox) plus the model of the UR5e
FROM isaacimi-mujoco

RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-ur-description ros-jazzy-xacro python3-opencv \
  && rm -rf /var/lib/apt/lists/*

ENV PYTHONPATH=/ws/isaacimi/src MUJOCO_GL=egl
WORKDIR /ws
CMD ["bash"]
