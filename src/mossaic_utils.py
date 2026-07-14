import json

import requests


def get_mossaic_batch_results(mossaic_base_url, narrative_text_batch):
    json_batch = []
    for id, narrative_text in narrative_text_batch:
        json_batch.append(
            {"record_document_id": f"{id}", "text": f"{narrative_text}"})

    predict_response = requests.post(f'{mossaic_base_url}/predict',
                                                 json=json_batch)

    json_result = json.loads(predict_response.text)

    return json_result
