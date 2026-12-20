"""Live-game bridge: screen capture and touch control of a real Android device over the scrcpy server.

    scrcpy_link  -- the scrcpy 5.1 server: push, adb tunnel, sockets, and the wire protocol
    capture      -- FrameSource: decoded frames from the video socket, newest-frame-wins
    control      -- DeviceProfile (measured screen geometry) + Controller (taps, card plays)
    hud          -- colour-probe reads: in a match?, own elixir, is a hand slot empty?
    probe        -- `python -m pipeline.live.probe`: stream rate, decode time, inject-to-visible latency
    smoke        -- `python -m pipeline.live.smoke`: scripted plays in a match you start, each one checked

Coordinates: the board frame of ``pipeline/obs_contract.py`` (18 x 32 tiles normalised to [0, 1], me at
the bottom) goes to FRAME-normalised screen coordinates through ``clashrl.actions.BoardWarp`` built from a
device profile in ``pipeline/live/devices/``, not from a deck's config.yaml: the deck configs' anchors
describe the capture their recordings came from, and this phone is a different capture.

Nothing here imports PyAV at module load except ``capture``; the protocol and geometry are plain Python
and are tested offline (``pipeline/tests/test_live_bridge.py``).
"""
