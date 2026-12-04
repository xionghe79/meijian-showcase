import asyncio

import httpx

from meijian_v2.main import app
from test_face_pilot import cartoon


def test_live_stream_blocks_prepare_and_cannot_resurrect_deleted_session():
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1:8770') as client:
            created = (await client.post('/api/v1/live/sessions')).json()
            path = '/api/v1/live/sessions/' + created['id']
            headers = {'Authorization': 'Bearer ' + created['token']}
            started, release = asyncio.Event(), asyncio.Event()
            async def content():
                yield cartoon()
                started.set()
                await release.wait()
            upload = asyncio.create_task(client.put(path + '/photos/0', headers=headers, content=content()))
            await started.wait()
            body = dict(views=['unknown', 'unknown'], mirrors=['unknown', 'unknown'], declarations={})
            assert (await client.post(path + '/prepare', headers=headers, json=body)).status_code == 409
            assert (await client.delete(path, headers=headers)).status_code == 200
            release.set()
            assert (await upload).status_code == 404
            assert (await client.get(path + '/report', headers=headers)).status_code == 404
    asyncio.run(run())
