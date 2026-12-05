import os
import swanlab

swanlab.login(api_key=os.environ["SWANLAB_API_KEY"])

swanlab.sync(
    dir_path="./defenses/swanlog/run-20251030_211700-c386bbc4",
    project_name="sync_test",
)
