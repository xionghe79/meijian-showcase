"""Run the local experiment on loopback only."""

import uvicorn


def main() -> None:
    uvicorn.run("meijian_v2.main:app", host="127.0.0.1", port=8870, access_log=False)


if __name__ == "__main__":
    main()
