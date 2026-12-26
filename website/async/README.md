# Teutonic SN3 dashboard

For the exact frontend, serve index.html and favicon.png at the web root and data.html under dashboard-v4/. Download https://teutonic.ai/dashboard-v4/live.json to dashboard-v4/live.json every 15 seconds. This is the only data dependency of the page. See data.html for definitions.

## Independent collector

Use Python 3.13 with requirements.txt installed. From this directory run

    python -m unittest discover
    python chain_reader.py --once
    python collector.py

For continuous updates run chain_reader.py and collector.py --loop in separate processes with a shared working directory. The reader starts with up to 2300 blocks, uses the public archive for older blocks and resumes at its last SQLite cursor. It can take a while to fill in the history. The Finney endpoints must offer historical storage, extrinsics and events. The collector reads the original validator feeds and writes state/live.json and state/blocks.json. Set TEU_STATE to select another directory. Serve only those two JSON files under /dashboard-v4/. No key or wallet is required. The optional --publish adapter is exclusively for the original site operator. Keep the state directory outside the web root.

The chain data starts at block 9808430 with earlier blocks for the rolling window. No signed operations. The displayed data is a snapshot, so changes in the price quote, validator head or chain tip between runs are normal. If a validator log is not yet complete the previous valid snapshot stays available.
