Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 1 items.

=== ITEM id=2d12ea33c6dcc0a8 ===
Gold sentences and facts:
Sentence 0: WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
  Fact 0.0: WIZE (1340 AM), branded WIZE AM 1340, is a commercial radio station in Springfield, Ohio.
  Fact 0.1: WIZE is owned by iHeartMedia, Inc. as part of its Dayton cluster.
  Fact 0.2: WIZE's main format is classic country targeted towards Springfield.
  Fact 0.3: WIZE's transmitter is located in Springfield.
  Fact 0.4: WIZE's former studios are located in Springfield.
Sentence 1: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 1.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 1.1: The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 1.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 1.3: The first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 1.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 1.5: Settlers from Kentucky, Virginia, and as far as North Carolina came to the city.
  Fact 1.6: By 1832, Senator Calhoun had fallen out of the favor with the public.
  Fact 1.7: By 1832, the town renamed itself Springfield after Springfield, Massachusetts.
  Fact 1.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley, known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 1.9: Springfield, Massachusetts had built itself up from frontier outpost to national power through ingenuity, an example that the newly named Springfield, Illinois, sought to emulate.
  Fact 1.10: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 1.11: Kaskaskia continued as the capital of the Illinois Territory through statehood in 1818 and through the first year as a state in 1819.
  Fact 1.12: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 1.13: Springfield became the third and current capital of Illinois in 1839.
  Fact 1.14: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 1.15: Abraham Lincoln's associates were nicknamed the 'Long Nine' for their combined height of 54 feet (16 m).
Sentence 2: Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
  Fact 2.0: Stoney Creek Township is one of eleven townships in Randolph County, Indiana.
  Fact 2.1: As of the 2010 census, Stoney Creek Township's population was 990.
  Fact 2.2: As of the 2010 census, Stoney Creek Township contained 425 housing units.
Sentence 3: Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's first capital.
  Fact 3.0: The county's motto is 'Where Illinois Began.'
  Fact 3.1: The county's motto is owing to its role in the state's history.
  Fact 3.2: The county contains the historically important village of Kaskaskia.
  Fact 3.3: Kaskaskia is Illinois's first capital.

Retrieved items:
<item 1>
Stevensville, Michigan
Stevensville is a village in Berrien County in the U.S. state of Michigan. The village lies within Lincoln Township. The population was 1,142 at the 2010
census.
</item 1>

<item 2>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 2>

<item 3>
Indianford, Wisconsin
Indianford (also Fosters Ferry, Fulton Center, Indian Ford, Morses Landing) is an unincorporated community located in the town of Fulton in Rock County,
Wisconsin, United States, on the Rock River. The Rock River is dammed at Indianford; this creates Lake Koshkonong upstream from the dam.
</item 3>

<item 4>
Stoney Creek Township, Randolph County, Indiana
Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
</item 4>

<item 5>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 5>

<item 6>
Warren, Kentucky
Warren is an unincorporated community and coal town in Knox County, Kentucky, United States. It was also known as Cumberland Station.
</item 6>

<item 7>
Hammertown, Ontario
Hammertown is a community located in the township of King, in Ontario, Canada, near the intersection of the 12th concession and 17th sideroad. It was once a
small hamlet which had a general store, blacksmith shop, a schoolhouse, and a post office. People who live in Hammertown provision most of their goods and
services from Nobleton, Bolton or Schomberg.
</item 7>

<item 8>
Tappan Zee Bridge (2017–present)
The New Tappan Zee Bridge, also known as the New NY Bridge and officially named the Governor Mario M. Cuomo Bridge after the late former governor Mario Cuomo,
is a twin cable - stayed bridge being built to replace the current original Tappan Zee Bridge over New York's Hudson River. The new bridges are to the north of
and roughly parallel to the existing Tappan Zee Bridge, and cross the Hudson River in a parallel east - to - west direction. In the final configuration, the
north span will carry the northbound traffic of I - 87, westbound traffic of I - 287, and a bicycle / pedestrian path, with the south span that will carry
southbound and eastbound traffic of I - 87 and I - 287, respectively. Construction began in 2013, and at 1: 36 A.M. on August 26, 2017, the north span
officially opened to westbound traffic. Eastbound traffic was switched onto the same span on October 6, 2017.
</item 8>

<item 9>
CJXY-FM
CJXY-FM is a Canadian radio station, broadcasting at 107.9 FM and serving the Hamilton, Ontario market, licensed to the nearby city of Burlington. The station
broadcasts an active rock format as "Y108". CJXY's studios are located on Main Street West (next to Highway 403) in Hamilton, while its transmitter is located
atop the Niagara Escarpment near Burlington.
</item 9>

<item 10>
Wausaukee (town), Wisconsin
Wausaukee is a town in Marinette County, Wisconsin, United States. The estimated population was 573 in 2011. The Village of Wausaukee is located within the
town. The unincorporated community of Cedarville is located partially in the town.
</item 10>

<item 11>
Falling Waters, West Virginia
Falling Waters is a census-designated place (CDP) on the Potomac River in Berkeley County, West Virginia. It is located along Williamsport Pike (US 11) north of
Martinsburg. According to the 2010 census, Falling Waters has a population of 876. An 1887 "Scientific American" article claimed that the first U.S. railroad
was built in Falling Waters in 1814.
</item 11>

<item 12>
New Town, Tasmania
New Town is a suburb of the city of Hobart, Tasmania, Australia, about north of the central business district of Hobart. One of the city's oldest suburbs, it is
now an inner city residential suburb. Many of its streets are lined with Federation style cottages. It is surrounded by the suburbs of North Hobart, Mount
Stuart, Lenah Valley and Moonah, with the Queen's Domain just to the south-east.
</item 12>

<item 13>
Saint Helena
In 1657, Oliver Cromwell granted the English East India Company a charter to govern Saint Helena and the following year the company decided to fortify the
island and colonise it with planters. The first governor, Captain John Dutton, arrived in 1659, making Saint Helena one of Britain's oldest colonies outside
North America and the Caribbean. A fort and houses were built. After the Restoration of the English monarchy in 1660, the East India Company received a royal
charter giving it the sole right to fortify and colonise the island. The fort was renamed James Fort and the town Jamestown, in honour of the Duke of York,
later James II of England.
</item 13>

<item 14>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 14>

<item 15>
Bridge in Clinton Township
Bridge in Clinton Township is a historic Pratt through truss bridge located in Clinton Township, Venango County, Pennsylvania. It was built by the Smith Bridge
Company of Toledo, Ohio in 1887. It measures and crosses the Scrubgrass Creek.
</item 15>

<item 16>
Eagle Tavern (Watkinsville, Georgia)
The Eagle Tavern is one of the earliest surviving structures in Watkinsville, Oconee County, Georgia, United States. The Eagle Tavern was built circa 1801 but
possibly as early as 1794. In the early part of the 19th century, the city of Watkinsville, Georgia was on the frontier of Creek and Cherokee Indian
Territories. The site of the tavern may also have been the site of Fort Edwards, a gathering place for settlers seeking protection from attack by the Creek and
Cherokee. The building housed a hotel until about 1930. The tavern was added to the National Register of Historic Places on 13 May 1970.
</item 16>

<item 17>
Copake Lake, New York
Copake Lake is a community (and census-designated place) in southern Columbia County, New York, United States. The population was 823 at the 2010 census.
</item 17>

<item 18>
Stoney Creek Township, Henry County, Indiana
Stoney Creek Township is one of thirteen townships in Henry County, Indiana, United States. As of the 2010 census, its population was 817 and it contained 348
housing units.
</item 18>

<item 19>
Waubonsie State Park
Waubonsie State Park is a state park of Iowa, US, located in the Loess Hills region. It is named for Chief Wabaunsee of Potawatomi tribe.
</item 19>

<item 20>
Southampton
The status of the town was changed by a later charter of Charles I by at once the formal separation from Portsmouth and the recognition of Southampton as a
county, In the charter dated 27 June 1640 the formal title of the town became 'The Town and County of the Town of Southampton'. These charters and Royal Grants,
of which there were many, also set out the governance and regulation of the town and port which remained the 'constitution' of the town until the local
government organisation of the later Victorian period which from about 1888 saw the setting up of County Councils across England and Wales and including
Hampshire County Council who now took on some of the function of Government in Southampton Town. In this regime, The Town and County of the Town of Southampton
also became a county borough with shared responsibility for aspects of local government. On 24 February 1964 the status changed again by a Charter of Elizabeth
II, creating the City and County of the City of Southampton.
</item 20>

<item 21>
New Albin, Iowa
New Albin is a city in Iowa Township, Allamakee County, Iowa, United States. It is the farthest northeast town in Iowa, located on the Mississippi River and the
Minnesota border. The population was 522 at the 2010 census.
</item 21>

<item 22>
Swastika, Ontario
Swastika ( or ) is a small community founded around a mining site in Northern Ontario, Canada in 1908. Today it is within the municipal boundaries of Kirkland
Lake, Ontario. It has frequently been noted on lists of unusual place names.
</item 22>

<item 23>
Jacksonville, Florida
Spain ceded Florida to the British in 1763 after the French and Indian War, and the British soon constructed the King's Road connecting St. Augustine to
Georgia. The road crossed the St. Johns River at a narrow point, which the Seminole called Wacca Pilatka and the British called the Cow Ford or Cowford; these
names ostensibly reflect the fact that cattle were brought across the river there. The British introduced the cultivation of sugar cane, indigo and fruits as
well the export of lumber. As a result, the northeastern Florida area prospered economically more than it had under the Spanish. Britain ceded control of the
territory back to Spain in 1783, after its defeat in the American Revolutionary War, and the settlement at the Cow Ford continued to grow. After Spain ceded the
Florida Territory to the United States in 1821, American settlers on the north side of the Cow Ford decided to plan a town, laying out the streets and plats.
They soon named the town Jacksonville, after Andrew Jackson. Led by Isaiah D. Hart, residents wrote a charter for a town government, which was approved by the
Florida Legislative Council on February 9, 1832.
</item 23>

<item 24>
Elm Street Stone Arch Bridge
The Elm Street Stone Arch Bridge is located along that street in Pine Hill, New York, United States. It is a short bridge built over Alton Creek in the early
20th century using stonemasonry techniques and an arch bridge design that had been employed in the Catskills since the 18th century, one. As one of the few
extant and intact bridges in that style in the region, it was listed on the National Register of Historic Places in 1996 along with the nearby Mill Street Stone
Arch Bridge. It is located in the Pine Hill Historic District.
</item 24>

<item 25>
Jones Point, New York
Jones Point is a hamlet located in the town of Stony Point in Rockland County in the state of New York, United States. Located north of Tomkins Cove; east of
Bear Mountain State Park; south of Iona Island; and west of the Hudson River. It is directly across the Hudson River from the city of Peekskill and lies at the
foot of Dunderberg Mountain.
</item 25>

<item 26>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 26>

<item 27>
History of Georgia (U.S. state)
Georgia has had five different capitals in its history. The first was Savannah, the seat of government during British colonial rule, followed by Augusta,
Louisville, Milledgeville, and Atlanta, the capital city from 1868 to the present day. The state legislature has gathered for official meetings in other places,
most often in Macon and especially during the American Civil War.
</item 27>

<item 28>
WHVW
WHVW (950 AM) is a radio station licensed to Hyde Park, New York that is noted for its eclectic format based on old-fashioned blues, jazz, country and Americana
music. In a time of corporate ownership of broadcast outlets, it is also one of only three Hudson Valley radio stations that are independently owned - the other
two being WTBQ in Warwick and WDST in Woodstock. WHVW broadcasts on 950 kHz with a power of 500 watts daytime and 57 watts nighttime from a tower located off
Route 9G in the Town of Hyde Park. Its studios are located at 316 Main Street in Poughkeepsie, New York.
</item 28>

<item 29>
Zec de la Bessonne
The Zec de la Bessonne is a "zone d'exploitation contrôlée" (controlled harvesting area) (ZEC) near La Tuque in administrative region of Mauricie, in Quebec, in
Canada. A territory of was assigned in 1978 to the Zec.
</item 29>

<item 30>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 30>

<item 31>
State of Goshen
Located in Tswana territory west of the Transvaal, Goshen existed as an independent nation for a short period; from 1882 to 1883 as the State of Goshen and,
after unification with neighbouring Stellaland, as the United States of Stellaland (Dutch: "Verenigde Staten van Stellaland") from 1883 to 1885.
</item 31>

<item 32>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 32>

<item 33>
Zec Trinité
The ZEC Trinity is a "zone d'exploitation contrôlée" (controlled harvesting zone) (ZEC) in the municipality of the town of Baie-Trinité, in the Manicouagan
Regional County Municipality (RCM), in the administrative region of Côte-Nord (North Shore), in Quebec, in Canada.
</item 33>

<item 34>
Richhill Township, Greene County, Pennsylvania
Richhill Township is a township in Greene County, Pennsylvania, United States. The population was 896 at the 2010 census, down from 1,062 at the 2000 census.
Ryerson Station State Park is a Pennsylvania state park on Duke Lake in the township.
</item 34>

<item 35>
Zec Jeannotte, Québec
The ZEC Jeannotte is a zone d'exploitation contrôlée (Controlled harvesting area), located in Lac-Édouard, in the administrative region of Mauricie, in Quebec,
in Canada.
</item 35>

<item 36>
Bartow, West Virginia
Bartow is a census-designated place (CDP) in Pocahontas County, West Virginia, USA. As of the 2010 census, its population was 111.
</item 36>

<item 37>
Battle of Stoney Creek
Battle of Stoney Creek Part of the War of 1812 Battle of Stoney Creek as portrayed by C.W. Jefferys Date 6 June 1813 Location present day Stoney Creek, Ontario
Result British victory Belligerents United Kingdom United States Commanders and leaders John Vincent John Harvey John Chandler (WIA) (POW) William H. Winder
(POW) Strength 700 3,400 of which 1,328 engaged Casualties and losses 23 killed 136 wounded 52 captured 3 missing 16 killed 38 wounded 100 captured
</item 37>

<item 38>
Nassau Valley Vineyards
Nassau Valley Vineyards was the first winery in the state of Delaware in the United States, and is currently the largest in the state. When jazz singer Peggy
Raley decided to open a winery in Delaware, she first had to get the local state legislature to pass a law allowing wineries in the state. By 1991 she drafted
the necessary legislation, and she obtained a license and opened the vineyard in 1993. Until October 2007, when Pizzadili Winery opened, it was the first and
only winery in the state. There are eight acres of property at the site, and it caters to the beach-bound tourist traffic in the area.
</item 38>

<item 39>
Kanije Eyalet
The province of Kanije was established in 1600 after the town of Kanije was captured from Habsburgs. This newly conquered area was joined with territory of
Zigetvar Province, which was formed in 1596 from some sanjaks of Budin Province (which had been expanded as a result of the Ottoman territorial gains during the
Long War) and Bosnia Province. The Kanije Eyalet existed until the capture of Kanije by Habsburg Monarchy in 1690. It was formally ceded to Habsburg Monarchy by
the Treaty of Karlowitz in 1699.
</item 39>

<item 40>
Crestwood High School (Georgia)
Crestwood High School, on Colonel Drive (Dunwoody, Georgia, United States) in what is now known as Sandy Springs, opened in the Fall of 1972 to relieve
overcrowding at nearby Roswell High School and North Springs High School.
</item 40>

<item 41>
Hobcaw Barony
Hobcaw Barony is a tract on a peninsula called Waccamaw Neck between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina. Much of Hobcaw
Barony is south of US Highway 17. The land was purchased by the investor, philanthropist, presidential advisor, and South Carolina native Bernard M. Baruch
between 1905 and 1907 for a winter hunting retreat. Later, his eldest child, Belle W. Baruch, began purchasing the property from her father beginning in 1936.
By 1956, Belle owned Hobcaw Barony entirely. Upon her death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research
preserve. The property includes more than 37 historic buildings and structures representative of the eras of both 18th & 19th century rice cultivation and 20th
century winter retreats. Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
</item 41>

<item 42>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 42>

<item 43>
Two Mile Square Reservation
The Two Mile Square Reservation or Two Mile Square Reserve was a tract of land in Ohio ceded by Native Americans to the United States of America in the Treaty
of Greenville in 1795. It was subsequently surveyed in a manner different from surrounding land, and lots sold to settlers.
</item 43>

<item 44>
WHRZ-LP
WHRZ-LP (104.1 FM) also known as The Z, is a non-commercial low-power FM radio station located in Spartanburg, South Carolina. The station is licensed by the
FCC to broadcast with an ERP of 47 watts (.047 kW).
</item 44>

<item 45>
Coldspring House
Coldspring House is an unincorporated locality and former roadhouse on the Cariboo Wagon Road in the Cariboo Country of the Central Interior of British
Columbia, Canada. Located just east of the confluence of Lightning Creek and the Swift River between Quesnel and Barkerville along that route. Only 8 km east
along that road from Cottonwood House, another roadhouse still operating as a store and campground today, as well as a provincial heritage property with a small
museum. Just farther along the route, which is today's BC Highway 26, is Beaver Pass House. All date from the era of the Cariboo Gold Rush and were busy
stopping places for travellers going to and from the goldfields.
</item 45>

<item 46>
Staunton, Illinois
Staunton is the second largest city in Macoupin County, Illinois, United States. As of the 2010 Census, the population was 5,139.
</item 46>

<item 47>
Browns Valley Township, Big Stone County, Minnesota
Browns Valley Township is a township in Big Stone County, Minnesota, United States. The population was 438 as of the 2000 census.
</item 47>

<item 48>
C. K. Schoonmaker Stone House
The C. K. Schoonmaker Stone House is located on Queens Highway near the hamlet of Kerhonkson, New York, United States, in the Ulster County town of Rochester.
It is a stone bank house erected in the early 19th century.
</item 48>

<item 49>
Hampton Double Square Historic District
The Hampton Double Square Historic District is a historic district located in Hampton, Iowa, United States. It has been listed on the National Register of
Historic Places since 2003. At the time of its nomination it contained 43 resources, which included 28 contributing buildings, two contributing sites, 10
non-contributing buildings, one non-contributing site, one non-contributing structures, and on non-contributing object. The town of Hampton was laid out by H.P.
Allen, who was the county surveyor, in June 1856. The original plat was eight blocks by eight blocks in the shape of an “L”. Near the center of the “L” was the
two-block, or double, square. While many county seats in Iowa have a courthouse square, the double square is a rarity. Four double squares were platted in Iowa,
but only those in Hampton and Sidney survived their early period of development. Estherville's square was platted as a four-block square, but its development
created a double square instead. Hampton has the only symmetrical double square plan in the state. The double square exemplifies the two primary functions of a
public square, both commercial and public development.
</item 49>

<item 50>
Winyah Bay
Winyah Bay is a coastal estuary that is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River in Georgetown County, in
eastern South Carolina. Its name comes from the Winyaw, who used to inhabit the region during the eighteenth century. The historic port city of Georgetown is
located on the bay, and the bay generally serves as the terminating point for the Grand Strand.
</item 50>

<item 51>
Sanjiang Church
Sanjiang Church (三江基督教堂) was a Christian church located in Yongjia County, near Wenzhou, in Zhejiang Province, China. The church was completed in December 2013.
The city of Wenzhou is a port city believed to have China's largest Christian community. Local Christians claim as many as 15 percent of the residents
Christians with the majority being Protestant. British missionary George Stott had set up churches in this area towards the end of the 19th century.
</item 51>

<item 52>
Horicon, New York
Horicon is a town in Warren County, New York, United States. It is part of the Glens Falls Metropolitan Statistical Area. Horicon's population was 1,389 at the
2010 census.
</item 52>

<item 53>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 53>

<item 54>
Stirling, New Jersey
Stirling is an unincorporated community located within Long Hill Township in Morris County, New Jersey, United States. The area is served as United States
Postal Service ZIP Code 07980.
</item 54>

<item 55>
Gold Creek, Idaho
Gold Creek is an unincorporated community in Shoshone County, Idaho, United States. Gold Creek is located on the St. Joe River southeast of Wallace.
</item 55>

<item 56>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 56>

<item 57>
Justice, West Virginia
Justice is a census-designated place in Mingo County, West Virginia, United States. Justice is located on U.S. Route 52 southeast of Gilbert. Justice has a post
office with ZIP code 24851. As of the 2010 census, its population was 412.
</item 57>

<item 58>
Hazelton, Idaho
Hazelton is a city in Jerome County, Idaho, United States. The population was 753 at the 2010 census. It is part of the Twin Falls, Idaho Micropolitan
Statistical Area.
</item 58>

<item 59>
Zilwaukee, Michigan
Zilwaukee is a city in Saginaw County in the U.S. state of Michigan. The 2010 Census places the population at 1,658. The city is adjacent to and was created
from Zilwaukee Township. It is the home of the Zilwaukee Bridge.
</item 59>

<item 60>
Minnesota State Capitol
The Minnesota State Capitol is the seat of government for the U.S. state of Minnesota, in its capital city of Saint Paul. It houses the Minnesota Senate,
Minnesota House of Representatives, the office of the Attorney General and the office of the Governor. The building also includes a chamber for the Minnesota
Supreme Court, although court activities usually take place in the neighboring Minnesota Judicial Center.
</item 60>

<item 61>
WNWZ
WNWZ (1410 AM, "Magic 104.9") is a radio station broadcasting an urban adult contemporary format, licensed to Grand Rapids, Michigan.
</item 61>

<item 62>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 62>

<item 63>
Vevay, Indiana
Vevay ( ) is a town located in Jefferson Township, Switzerland County, Indiana, United States, along the Ohio River. It is the county seat of Switzerland
County. The population was 1,683 at the 2010 census.
</item 63>

<item 64>
Pine Island (Ontario)
Pine Island is an island of Northern Ontario, Canada, in the northwestern portion of Lake Huron, near the mouth of the St. Marys River, which connects Lake
Huron with Lake Superior. It has a mix of year-round and seasonal (cottage) residents. Some of them live near the island; and some of those neighbors live on
other smaller islands nearby. During the night, a nearby lighthouse blinks with an interval of approximately 3 seconds. The lighthouse is located on Matthew's
Island, used seasonally by the Matthew's family. This island is geographically close to St. Joseph Island.
</item 64>

<item 65>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 65>

<item 66>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 66>

<item 67>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 67>

<item 68>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 68>

<item 69>
Watson Island (British Columbia)
Watson Island is an island in the Queen Charlotte Strait region of the Central Coast of British Columbia, Canada, located to the north of North Broughton Island
in the entrance to Mackenzie Sound.
</item 69>

<item 70>
Powwow Pond
Powwow Pond is a water body in Rockingham County in southeastern New Hampshire, United States. The outlet of the pond is located in the town of East Kingston,
but most of the lake lies in the town of Kingston. The Powwow River, the outlet of the pond, flows to the Merrimack River in Amesbury, Massachusetts.
</item 70>

<item 71>
Corus Quay
Corus Quay, originally named First Waterfront Place, is an eight-storey commercial office tower located on a waterfront site in Toronto, Ontario, Canada. The
building is the first major development planned for the East Bayfront district, and completed construction at the foot of Jarvis Street. Corus Quay is Corus
Entertainment's new Toronto headquarters, consolidating its 10 locations and 1,200 employees into one site. The building was being developed by the Toronto
Economic Development Corporation (TEDCO), a city agency. Funding for the project came from TEDCO's equity, city loans and a million contribution from the city
contributed via Waterfront Toronto.
</item 71>

<item 72>
Lot 66, Prince Edward Island
Lot 66 is a township in Kings County, Prince Edward Island, Canada. It is part of St. George's Parish. Lot 66 was not distributed in the 1767 land lottery, but
was reserved as demesne lands of the Crown.
</item 72>

<item 73>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 73>

<item 74>
WFFG-FM
WFFG-FM (100.3 FM), known as "Froggy 100.3", is a country music radio station in the United States, licensed to Warrensburg, New York, and owned by Pamal
Broadcasting. The station broadcasts 24 hours a day on 100.3 MHz with 1,450 watts effective radiated power from a transmitter located near Black Spruce mountain
in the town of Warrensburg, Warren County, New York. (shared with WCKM-FM, WCQL and the former location of WNYQ, now WQSH in the Albany market), and serves the
Adirondack Region and the Capital District of New York.
</item 74>

<item 75>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 75>

<item 76>
States of Nigeria
The Federal Capital Territory was established in 1991. In 1987 two new states were established, followed by another nine in 1991, bringing the total to 30. The
latest change, in 1996, resulted in the present number of 36 states.
</item 76>

<item 77>
Washington (state)
Washington (/ ˈwɒʃɪŋtən / (listen)) is a state in the Pacific Northwest region of the United States. Named after George Washington, the first President of the
United States, the state was made out of the western part of the Washington Territory, which had been ceded by Britain in 1846 in accordance with the Oregon
Treaty in the settlement of the Oregon boundary dispute. It was admitted to the Union as the 42nd state in 1889. Olympia is the state capital. Washington is
sometimes referred to as Washington State or the State of Washington to distinguish it from Washington, D.C., the capital of the U.S., which is often shortened
to Washington.
</item 77>

<item 78>
CJCW
CJCW is a Canadian radio station broadcasting at 590 AM in Sussex, New Brunswick. The station plays an adult contemporary format and is owned & operated by the
Maritime Broadcasting System. The station has been on the air since June 1975.
</item 78>

<item 79>
Cascade City
Cascade City or Cascade was a Canadian Pacific Railway construction era boom town in the Boundary Country of the West Kootenay region of British Columbia,
Canada. Because of its location near the Canada–United States border, it was also called the "Gateway to the Boundary Country".
</item 79>

<item 80>
York, Upper Canada
The Town of York was the second capital of the district of Upper Canada and the predecessor to Toronto (1834). It was established in 1793 by Lieutenant -
Governor John Graves Simcoe as a ``temporary ''location for the capital of Upper Canada, while he made plans to build a capital near today's London, Ontario.
Simcoe renamed the location York after Prince Frederick, Duke of York and Albany, George III's second son. Simcoe gave up his plan to build a capital at London,
and York became the permanent capital of Upper Canada on February 1, 1796. That year Simcoe returned to Britain and was temporarily replaced by Peter Russell.
</item 80>

<item 81>
WIKK
WIKK (103.5 FM, "The Eagle") is a radio station broadcasting a classic rock format and licensed to serve the community of Newton, Illinois, United States. The
station is currently owned by Forcht Broadcasting and features programming from Westwood One.
</item 81>

<item 82>
St. John's, Newfoundland and Labrador
St. John's served as the capital city of the Colony of Newfoundland and the Dominion of Newfoundland before Newfoundland became Canada's tenth province in 1949.
The city now serves as the capital of Newfoundland and Labrador, therefore the provincial legislature is located in the city. The Confederation Building,
located on Confederation Hill, is home to the House of Assembly along with the offices for the Members of the House of Assembly (MHAs) and Ministers. The city
is represented by ten MHAs, four who are members of the governing Progressive Conservative Party, three that belong to the New Democratic Party (NDP), and three
that belong to the Liberal Party. Lorraine Michael, leader of the NDP since 2006, represents the district of Signal Hill-Quidi Vidi.
</item 82>

<item 83>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 83>

<item 84>
Winding Gulf, West Virginia
Winding Gulf is an unincorporated community in Raleigh County, West Virginia, United States. Winding Gulf is located on Winding Gulf south of Sophia.
</item 84>

<item 85>
Wil
Wil is the third largest city in the Canton of St. Gallen, after the city of St. Gallen and Rapperswil-Jona, a twin city that merged in 2006. The municipality
of Bronschhofen merged into Wil on 1 January 2013. After the merger the Community Identification Number changed from 3425 to 3427.
</item 85>

<item 86>
Kremlin, Wisconsin
Kremlin is an unincorporated community located in the town of Pembine, Marinette County, Wisconsin, United States. Kremlin is located on the Canadian National
Railway southeast of Niagara.
</item 86>

<item 87>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 87>

<item 88>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 88>

<item 89>
Hill, Wisconsin
Hill is a town in Price County, Wisconsin, United States. The population was 364 at the 2000 census. Timms Hill, the highest point in Wisconsin, is located in
the town of Hill.
</item 89>

<item 90>
Harare
The city was founded in 1890 by the Pioneer Column, a small military force of the British South Africa Company, and named Fort Salisbury after the British prime
minister Lord Salisbury. Company administrators demarcated the city and ran it until Southern Rhodesia achieved responsible government in 1923. Salisbury was
thereafter the seat of the Southern Rhodesian (later Rhodesian) government and, between 1953 and 1963, the capital of the Central African Federation. It
retained the name Salisbury until 1982, when it was renamed Harare on the second anniversary of Zimbabwean independence.
</item 90>

<item 91>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 91>

<item 92>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 92>

<item 93>
White Stone, Virginia
White Stone is a town in Lancaster County, Virginia, United States. The population was 352 at the 2010 census. The name "White Stone" refers to the
accumulations of white stones in the area's waterways. The stones were dumped there in the colonial era by British ships that dumped their stone ballast to make
room for cargo like tobacco to carry back to England.
</item 93>

<item 94>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 94>

<item 95>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 95>

<item 96>
Almond Township, Big Stone County, Minnesota
Almond Township is a township in Big Stone County, Minnesota, United States. The population was 190 as of the 2000 census. Almond Township was organized in
1880.
</item 96>

<item 97>
Capital of the Netherlands
Although the proper legal status of Amsterdam as capital of the Netherlands is of recent date, the city has been uniformly recognised as capital ever since
1814. This is partly because it is a Royal City, used not only for the inauguration of kings, but also for royal weddings (note though that royal burials take
place in Delft), and also because of its dominant position in Dutch history. From the end of the 16th century the city grew rapidly to become the largest and
most powerful city in the Netherlands and the main centre of trade, commerce, finance and culture.
</item 97>

<item 98>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 98>

<item 99>
Eramosa Karst
The Eramosa Karst is a provincially significant Earth Science Area of Natural and Scientific Interest in Ontario, Canada, located in Stoney Creek, a constituent
community of the City of Hamilton, and immediately south of the Niagara Escarpment.
</item 99>

<item 100>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 100>
=== END ITEM id=2d12ea33c6dcc0a8 ===
