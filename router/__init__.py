from app.resource.trigger_onnx import TriggerOnnx

def register_routes(api):
    api.add_resource(TriggerOnnx,"/triggeronnx")


