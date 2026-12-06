"""Render a .SC2Replay to an .mp4 without pysc2's interactive pygame viewer.

pysc2.bin.play's live renderer crashes on this machine (NVIDIA + Wayland GL
context / buffer issues). This script uses the same underlying SC2 API to
request RGB-rendered frames, but writes them straight to a video file via
imageio instead of pushing them through pygame's window/GL code.

Usage:
    python replay_to_video.py <replay.SC2Replay> <output.mp4> [--fps 22.4]
"""
import argparse
import sys

import imageio
import numpy as np
from absl import flags
from pysc2 import run_configs
from pysc2.lib import features, point, replay
from s2clientprotocol import sc2api_pb2 as sc_pb

flags.FLAGS(sys.argv[:1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("replay_path")
    parser.add_argument("output_path")
    parser.add_argument("--fps", type=float, default=22.4)
    parser.add_argument("--resolution", type=int, default=800)
    parser.add_argument("--step_mul", type=int, default=1)
    parser.add_argument("--distance", type=float, default=18.0,
                        help="Observer camera distance (smaller = more zoomed in). "
                             "The old follow-units camera was fixed and far; this "
                             "controls how tight the shot is on the units.")
    args = parser.parse_args()

    run_config = run_configs.get()
    replay_data = run_config.replay_data(args.replay_path)
    version = replay.get_replay_version(replay_data)
    run_config = run_configs.get(version=version)

    interface = sc_pb.InterfaceOptions()
    interface.raw = True  # needed for unit tags, to drive the observer camera
    interface.score = True
    res = point.Point(args.resolution, int(args.resolution * 0.75))
    res.assign_to(interface.render.resolution)
    res.assign_to(interface.render.minimap_resolution)

    start_replay = sc_pb.RequestStartReplay(
        replay_data=replay_data,
        options=interface,
        disable_fog=False,
        observed_player_id=1,
    )

    with run_config.start(want_rgb=True) as controller:
        info = controller.replay_info(replay_data)
        print(str(info))
        if info.local_map_path:
            start_replay.map_data = run_config.map_data(
                info.local_map_path, len(info.player_info))
        controller.start_replay(start_replay)

        writer = imageio.get_writer(args.output_path, fps=args.fps)
        frame_count = 0
        last_tags = None
        try:
            while True:
                controller.step(args.step_mul)
                obs = controller.observe()

                # Keep the observer camera centered on the battle AND zoomed in.
                # The old camera_follow_units call tracked the units but left the
                # camera at SC2's default (far) observer distance, so on maps like
                # 3m -- which sit on the edge of a floating platform -- the units
                # ended up as tiny specks at the top of the frame with most of the
                # screen wasted on the platform underside and skybox. Instead we
                # compute the centroid of the living units each step and issue a
                # camera_move to it with an explicit (closer) distance, which both
                # centers the shot and controls the zoom.
                units = obs.observation.raw_data.units
                if units and not obs.player_result:
                    cx = sum(u.pos.x for u in units) / len(units)
                    cy = sum(u.pos.y for u in units) / len(units)
                    action = sc_pb.ObserverAction()
                    action.camera_move.world_pos.x = cx
                    action.camera_move.world_pos.y = cy
                    action.camera_move.distance = args.distance
                    controller.observer_act(action)

                frame = features.Feature.unpack_rgb_image(
                    obs.observation.render_data.map).copy()
                writer.append_data(frame)
                frame_count += 1
                if obs.player_result:
                    break
        finally:
            writer.close()

    print("Wrote %d frames to %s" % (frame_count, args.output_path))


if __name__ == "__main__":
    main()
