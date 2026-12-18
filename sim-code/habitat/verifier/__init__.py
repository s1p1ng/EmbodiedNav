def build_agent(visualizer, config, **options):
    from vlnce_baselines.agent import VLMReasoningAgent

    task = options.setdefault("task_type", getattr(config, "TASK_TYPE", "VLN"))
    memory = options.setdefault("use_todo_list", getattr(config.EVAL, "USE_TODO_LIST", True))
    subgoals = memory and getattr(config.EVAL, "USE_SUBGOAL_VERIFIER", False)
    stop = getattr(config.EVAL, "USE_STOP_VERIFIER", False)
    if task != "OBJNAV" or not (subgoals or stop):
        return VLMReasoningAgent(visualizer, **options)

    from .agent import VerifiedAgent
    from .stop import DepthSettings

    settings = None
    if stop:
        sensor = config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR
        settings = DepthSettings(
            minimum=sensor.MIN_DEPTH,
            maximum=sensor.MAX_DEPTH,
            normalized=getattr(sensor, "NORMALIZE_DEPTH", True),
            stop_distance=config.TASK_CONFIG.TASK.SUCCESS_DISTANCE,
        )

    return VerifiedAgent(
        visualizer, use_subgoal_verifier=subgoals, use_stop_verifier=stop,
        depth_settings=settings, **options
    )
