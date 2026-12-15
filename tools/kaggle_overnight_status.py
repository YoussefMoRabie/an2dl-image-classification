"""Query authenticated Kaggle statuses and weekly accelerator quota."""
import json
import sys
from kaggle import api
from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest, ApiGetKernelSessionStatusRequest

with api.build_kaggle_client() as client:
    service = client.kernels.kernels_api_client
    if len(sys.argv)==3 and sys.argv[1]=="--cancel-session":
        request=ApiCancelKernelSessionRequest()
        request.kernel_session_id=int(sys.argv[2])
        result=service.cancel_kernel_session(request)
        if result.error_message:
            raise RuntimeError(result.error_message)
        print(json.dumps({"cancel_requested":True}))
        sys.exit()
    quota = service.get_accelerator_quota_statistics().gpu_quota
    statuses = {}
    for ref in sys.argv[1:]:
        req = ApiGetKernelSessionStatusRequest()
        req.user_name, req.kernel_slug, *version = ref.split("/")
        if version:
            req.version_label=f"v{int(version[0])}"
        result = service.get_kernel_session_status(req)
        statuses[ref] = {"status":result.status.name,"failure":result.failure_message}
    print(json.dumps({"remaining_hours":(quota.total_time_allowed-quota.time_used).total_seconds()/3600,
                      "used_hours":quota.time_used.total_seconds()/3600,
                      "reserved_hours":quota.time_reserved.total_seconds()/3600 if quota.time_reserved else 0,
                      "statuses":statuses}))
