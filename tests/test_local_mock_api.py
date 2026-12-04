import asyncio
from io import BytesIO

from httpx import ASGITransport, AsyncClient
from PIL import Image

from meijian_v2.main import app


def test_mock_upload_authorize_execute_and_clear():
    async def run():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8770") as client:
            created = await client.post('/api/v1/mock/sessions')
            assert created.status_code == 200
            data = created.json()
            path = '/api/v1/mock/sessions/' + data['id']
            headers = {'Authorization': 'Bearer ' + data['token']}
            assert (await client.get(path + '/report')).status_code == 403
            assert (await client.post(path + '/prepare', headers=headers)).status_code == 409
            image = BytesIO()
            Image.new('RGB', (32, 32)).save(image, format='PNG')
            for slot in (0, 1):
                assert (await client.put(path + f'/photos/{slot}', content=image.getvalue(), headers=headers)).status_code == 200
            prepared = (await client.post(path + '/prepare', headers=headers)).json()
            body = dict(revision=prepared['revision'], challenge=prepared['challenge'], confirmed=False)
            assert (await client.post(path + '/execute', json=body, headers=headers)).status_code == 403
            body['confirmed'] = True
            first = await client.post(path + '/execute', json=body, headers=headers)
            assert first.status_code == 200
            assert (await client.post(path + '/execute', json=body, headers=headers)).json() == first.json()
            report = (await client.get(path + '/report', headers=headers)).json()
            assert len(report['regions']) == 34 and report['remote_api_called'] is False
            assert report['execution_count'] == 1
            await client.put(path + '/photos/0', content=image.getvalue(), headers=headers)
            assert (await client.post(path + '/execute', json=body, headers=headers)).status_code == 409
            assert (await client.get(path + '/report', headers=headers)).status_code == 409
            assert (await client.delete(path, headers=headers)).status_code == 200
            assert (await client.get(path + '/report', headers=headers)).status_code == 404
    asyncio.run(run())


def test_mock_rejects_foreign_origin_and_invalid_image():
    async def run():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8770") as client:
            assert (await client.post('/api/v1/mock/sessions', headers={'Origin': 'https://other.example'})).status_code == 403
            data = (await client.post('/api/v1/mock/sessions')).json()
            path = '/api/v1/mock/sessions/' + data['id']
            headers = {'Authorization': 'Bearer ' + data['token']}
            result = await client.put(path + '/photos/0', content=b'PRIVATE_BAD_IMAGE', headers=headers)
            assert result.status_code == 422 and 'PRIVATE' not in result.text
            assert result.headers['cache-control'] == 'no-store'
            await client.delete(path, headers=headers)
    asyncio.run(run())
