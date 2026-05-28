from roboflow import Roboflow
rf = Roboflow(api_key="NVZzoji677YduUh5jnyx")
project = rf.workspace("al-zakaria").project("segmentasi-glioma")
dataset = project.version(1).download("coco")