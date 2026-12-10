"""Derived FBX/BVH saving with optional face sidecars."""
def main(emit):
    import argparse,sys,time
    from pathlib import Path
    from .compute_policy import configure_worker_cpu
    stage=sys.argv[1]
    configure_worker_cpu(stage)
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(sys.argv[2:]);started=time.monotonic()
    from .face_export import plan, publish
    from . import box_export
    try:
        sidecars=plan(args.output,stage)
        try:boxes=box_export.plan(args.output,stage)
        except Exception as error:boxes=[];emit('info',message=f'Box export skipped: {error}',box_error=f'Box export skipped: {error}')
        if stage=='save_fbx':
            from .fbx_export import run
        else:
            from .export_copy import run
        count=run(args.output,emit)
        publish(sidecars,emit)
        box_export.publish(boxes,emit)
    except Exception as error:
        import traceback
        traceback.print_exc()
        emit('failed',stage=stage,message=str(error))
        return 1
    emit('complete',stage=stage,files=count,elapsed=time.monotonic()-started)
    return 0
