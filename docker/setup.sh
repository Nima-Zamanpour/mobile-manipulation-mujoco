#!/usr/bin/env bash
# Runs a command with ROS 2
source /opt/ros/jazzy/setup.bash
# With RViz, there are many programs. By default, CycloneDDS only allows about 30 on one computer.
export CYCLONEDDS_URI='<CycloneDDS><Domain><Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>119</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>'
exec "$@"
