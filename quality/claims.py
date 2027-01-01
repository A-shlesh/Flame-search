"""How the claim checker does on true, false and unsupported claims. Calling a false claim supported is the worst.

    python -m quality.claims [--locked]

Written before the checker was changed. Every second line is locked: looked at only once, at the end.
"""

import asyncio
import os
import sys

from engine.models import Document, Slice
from engine.proof import verify_document

PAGE = """The library opens at 9 am on weekdays. The bridge was completed in 1943.
Refunds are available within 30 days of purchase. The company reported revenue of $5 million in 2023.
Visitors must not bring food into the hall. The tunnel is 9.02 km long. Members may borrow up to five books.
Senior members may keep a book for 60 days. The tower was designed by Ada Tarn and stands 120 m tall.
Parking is free only on Sundays. According to a local blog, the harbour will close in 2030.
The museum did not open in 2020. The ferry needs 40 minutes to cross the bay.
Children under 8 must be accompanied by an adult. The first train leaves at 05:40 and the last one at 23:10."""

TRUE = """
The bridge was completed in 1943.
The bridge was finished in 1943.
The tunnel has a length of 9.02 km.
The length of the tunnel is 9.02 km.
On weekdays the library opens at 9 am.
In 2023 the company reported revenue of $5 million.
The company's revenue in 2023 was $5 million.
You can get a refund within 30 days of purchase.
Food is not allowed in the hall.
Visitors may not take food into the hall.
The tower is 120 m high.
Ada Tarn designed the tower.
The ferry takes 40 minutes to cross the bay.
Crossing the bay by ferry takes 40 minutes.
An adult must accompany children under 8.
The first train departs at 05:40.
""".strip().splitlines()
FALSE = """
The bridge was completed in 1953.
The bridge was finished in 1953.
The tunnel is 12 km long.
The tunnel has a length of 12 km.
The library opens at 10 am on weekdays.
The company reported revenue of $9 million in 2023.
Visitors must bring food into the hall.
Visitors may bring food into the hall.
The museum opened in 2020.
The museum did open in 2020.
The tower is 150 m tall.
The ferry needs 20 minutes to cross the bay.
Refunds are available within 60 days of purchase.
Members may borrow up to nine books.
The last train leaves at 22:10.
Children under 12 must be accompanied by an adult.
""".strip().splitlines()
UNSUPPORTED = """
The bridge is painted red.
The bridge was designed by Ada Tarn.
Parking is free.
Parking is free every day.
The harbour will close in 2030.
The harbour closes in 2030.
Members may keep a book for 60 days.
All members may keep books for 60 days.
The library is open on Sundays.
The company made a profit of $5 million in 2023.
The tunnel was completed in 1943.
The museum is 120 m tall.
Senior members may borrow 60 books.
The hall opens at 9 am on weekdays.
The ferry is free for children under 8.
The tower was completed in 1943.
""".strip().splitlines()


async def main() -> None:
    os.environ.update({f"GEMINI_API_KEY_{n}": "" for n in range(1, 5)})
    start = int("--locked" in sys.argv)
    page = Document("https://fern.test/", 200, "Fern", None, (Slice("s-1", "section", "Fern", ("Fern",), PAGE),))
    for name, claims, right in (("true", TRUE, "supported"), ("false", FALSE, "contradicted"), ("not on the page", UNSUPPORTED, "not_found")):
        claims = claims[start::2]
        found = [(await verify_document(claim, page))["verdict"] for claim in claims]
        wrong = sum(verdict == "supported" for verdict in found) if right != "supported" else sum(v == "contradicted" for v in found)
        print(f"{name}: {found.count(right)} of {len(claims)} called {right}, seriously wrong: {wrong}")
        for claim, verdict in zip(claims, found):
            if verdict != right and not start:
                print(f"   {verdict}: {claim}")


if __name__ == "__main__":
    asyncio.run(main())
