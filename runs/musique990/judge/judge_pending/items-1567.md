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

=== ITEM id=b829d1e1c0576511 ===
Gold sentences and facts:
Sentence 0: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 0.0: The Tucson metro area is served by many local television stations.
  Fact 0.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 0.2: The Tucson DMA has 433,310 homes.
  Fact 0.3: The Tucson DMA has 0.39% of the total U.S. homes.
  Fact 0.4: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 0.5: KVOA 4 is an NBC station serving Tucson.
  Fact 0.6: KGUN 9 is an ABC station serving Tucson.
  Fact 0.7: KMSB-TV 11 is a Fox station serving Tucson.
  Fact 0.8: KOLD-TV 13 is a CBS station serving Tucson.
  Fact 0.9: KTTU 18 is a My Network TV station serving Tucson.
  Fact 0.10: KWBA 58 is a The CW station serving Tucson.
  Fact 0.11: KUAT-TV 6 is a PBS affiliate.
  Fact 0.12: KUAT-TV 6 is run by the University of Arizona.
  Fact 0.13: Sister station KUAS 27 is run by the University of Arizona.
Sentence 1: Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
  Fact 1.0: Summit is a census-designated place (CDP) in Pima County, Arizona, United States.
  Fact 1.1: The population of Summit was 3,702 at the 2000 census.
Sentence 2: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 2.0: Pima County Natural Resources, Parks and Recreation is an agency within Pima County, Arizona.
  Fact 2.1: Pima County Natural Resources, Parks and Recreation manages the natural resources of Pima County.
  Fact 2.2: Pima County Natural Resources, Parks and Recreation manages the parks of Pima County.
  Fact 2.3: Pima County Natural Resources, Parks and Recreation manages the recreation offerings of Pima County.
  Fact 2.4: Pima County Natural Resources, Parks and Recreation's responsibilities include Tucson, AZ.

Retrieved items:
<item 1>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 1>

<item 2>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 2>

<item 3>
Richhill Township, Greene County, Pennsylvania
Richhill Township is a township in Greene County, Pennsylvania, United States. The population was 896 at the 2010 census, down from 1,062 at the 2000 census.
Ryerson Station State Park is a Pennsylvania state park on Duke Lake in the township.
</item 3>

<item 4>
Mount View High School (Maine)
Mount View High School is a public high school located in Thorndike, Maine, United States. The school is a part of Maine School Administrative District 3, and
serves students from the towns of Brooks, Freedom, Jackson, Knox, Liberty, Monroe, Montville, Thorndike, Troy, Unity and Waldo.
</item 4>

<item 5>
Ore Run
Ore Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson Township.
Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain Formation and the
Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, and the Oquaga association.
</item 5>

<item 6>
Blue Springs, Missouri
Blue Springs is a city located in the U.S. state of Missouri and within Jackson County. Blue Springs is located 19 miles (31 km) east of downtown Kansas City,
Missouri and is the eighth largest city in the Kansas City Metropolitan Area. As of the 2010 United States Census the population was 52,575, tying it for 10th
largest city in the state of Missouri with St. Peters. In 2010, CNN / Money Magazine ranked Blue Springs 49th on its list of the 100 Best Places to Live in the
United States.
</item 6>

<item 7>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 7>

<item 8>
Somerset
The usefulness of the canals was short-lived, though some have now been restored for recreation. The 19th century also saw the construction of railways to and
through Somerset. The county was served by five pre-1923 Grouping railway companies: the Great Western Railway (GWR); a branch of the Midland Railway (MR) to
Bath Green Park (and another one to Bristol); the Somerset and Dorset Joint Railway, and the London and South Western Railway (L&SWR). The former main lines of
the GWR are still in use today, although many of its branch lines were scrapped under the notorious Beeching Axe. The former lines of the Somerset and Dorset
Joint Railway closed completely, as has the branch of the Midland Railway to Bath Green Park (and to Bristol St Philips); however, the L&SWR survived as a part
of the present West of England Main Line. None of these lines, in Somerset, are electrified. Two branch lines, the West and East Somerset Railways, were rescued
and transferred back to private ownership as "heritage" lines. The fifth railway was a short-lived light railway, the Weston, Clevedon and Portishead Light
Railway.
</item 8>

<item 9>
Brigham Young University
The main campus in Provo, Utah, United States sits on approximately 560 acres (2.3 km2) nestled at the base of the Wasatch Mountains and includes 295 buildings.
The buildings feature a wide variety of architectural styles, each building being built in the style of its time. The grass, trees, and flower beds on BYU's
campus are impeccably maintained. Furthermore, views of the Wasatch Mountains, (including Mount Timpanogos) can be seen from the campus. BYU's Harold B. Lee
Library (also known as "HBLL"), which The Princeton Review ranked as the No. 1 "Great College Library" in 2004, has approximately 8½ million items in its
collections, contains 98 miles (158 km) of shelving, and can seat 4,600 people. The Spencer W. Kimball Tower, shortened to SWKT and pronounced Swicket by many
students, is home to several of the university's departments and programs and is the tallest building in Provo, Utah.
</item 9>

<item 10>
Walker Pond
Walker Pond is a body of water in Sturbridge, Massachusetts, situated off Route 49 on the way to Wells State Park.
</item 10>

<item 11>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 11>

<item 12>
Bozeman, Montana
Bozeman is a city in and the seat of Gallatin County, Montana, United States. Located in southwest Montana, the 2010 census put Bozeman's population at 37,280
and by 2016 the population rose to 45,250, making it the fourth largest city in Montana. It is the principal city of the Bozeman, MT Micropolitan Statistical
Area, consisting of all of Gallatin County with a population of 97,304. It is the largest Micropolitan Statistical Area in Montana and is the third largest of
all of Montana's statistical areas.The city is named after John M. Bozeman who established the Bozeman Trail and was a founder of the town in August 1864. The
town became incorporated in April 1883 with a city council form of government and in January 1922 transitioned to its current city manager/city commission form
of government. Bozeman was elected an All-America City in 2001 by the National Civic League.Bozeman is home to Montana State University. The local newspaper is
the Bozeman Daily Chronicle, and the city is served by Bozeman Yellowstone International Airport.
</item 12>

<item 13>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 13>

<item 14>
Hazelton, Idaho
Hazelton is a city in Jerome County, Idaho, United States. The population was 753 at the 2010 census. It is part of the Twin Falls, Idaho Micropolitan
Statistical Area.
</item 14>

<item 15>
Staunton, Illinois
Staunton is the second largest city in Macoupin County, Illinois, United States. As of the 2010 Census, the population was 5,139.
</item 15>

<item 16>
Belview, Virginia
Belview is a census-designated place in Montgomery County, Virginia, just southeast of Radford Army Ammunition Plant. The population as of the 2010 Census was
891.
</item 16>

<item 17>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 17>

<item 18>
Portland, Oregon
Though much of downtown Portland is relatively flat, the foothills of the Tualatin Mountains, more commonly referred to locally as the ``West Hills '', pierce
through the northwest and southwest reaches of the city. Council Crest Park, commonly thought of as the highest point within city limits, is in the West Hills
and rises to an elevation of 1,073 feet (327 m) The city's actual high point is a little - known and infrequently accessed point (1,180 feet) near Forest Park.
The highest point east of the river is Mt. Tabor, an extinct volcanic cinder cone, which rises to 636 feet (194 m). Nearby Powell Butte and Rocky Butte rise to
614 feet (187 m) and 612 feet (187 m), respectively. To the west of the Tualatin Mountains lies the Oregon Coast Range, and to the east lies the actively
volcanic Cascade Range. On clear days, Mt. Hood and Mt. St. Helens dominate the horizon, while Mt. Adams and Mt. Rainier can also be seen in the distance.
</item 18>

<item 19>
Somerset
The people of Somerset are mentioned in the Anglo-Saxon Chronicle's entry for AD 845, in the inflected form "Sumursætum", and the county is recorded in the
entry for 1015 using the same name. The archaic name Somersetshire was mentioned in the Chronicle's entry for 878. Although "Somersetshire" was in common use as
an alternative name for the county, it went out of fashion in the late 19th century, and is no longer used possibly due to the adoption of "Somerset" as the
county's official name after the establishment of the county council in 1889. As with other counties not ending in "shire," the suffix was superfluous, as there
was no need to differentiate between the county and a town within it.
</item 19>

<item 20>
Colonial Heights, Tennessee
Colonial Heights is a census-designated place (CDP) in Sullivan County, Tennessee, United States. The population was 6,934 at the 2010 census. It is part of the
Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area –
commonly known as the "Tri-Cities" region.
</item 20>

<item 21>
Peggy Littleton
Peggy "Peg" Littleton is the county commissioner for Colorado Springs, Colo., the second-largest city in Colorado and the 41st-largest city in the United
States. Her Commissioner District 5 is a jurisdiction of El Paso County, Colo., the state's most populous county.
</item 21>

<item 22>
Summit, Arizona
Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
</item 22>

<item 23>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2017, the city's estimated population was
309,180. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.6 million
residents.
</item 23>

<item 24>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 24>

<item 25>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 25>

<item 26>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 26>

<item 27>
WCCO-TV
WCCO-TV, virtual channel 4 (UHF digital channel 32), is a CBS owned-and-operated television station, licensed to Minneapolis, Minnesota, United States and
serving the Twin Cities television market. The station is owned by the CBS Television Stations subsidiary of CBS Corporation. WCCO-TV's studios are located on
South 11th Street along Nicollet Mall in downtown Minneapolis, and its transmitter is located at the Telefarm complex in Shoreview, Minnesota.
</item 27>

<item 28>
Coles Creek (Pennsylvania)
Coles Creek (also known as Cole's Creek) is a tributary of Fishing Creek, in Columbia County, Pennsylvania and Sullivan County, Pennsylvania, in the United
States. It is long and is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form
Fishing Creek. The creek is on the edge of Columbia County and parts of its watershed are in Luzerne County.
</item 28>

<item 29>
Stoney Creek Township, Randolph County, Indiana
Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
</item 29>

<item 30>
Hill, Wisconsin
Hill is a town in Price County, Wisconsin, United States. The population was 364 at the 2000 census. Timms Hill, the highest point in Wisconsin, is located in
the town of Hill.
</item 30>

<item 31>
Mud Run (Green Creek tributary)
Mud Run is a tributary of Green Creek in Columbia County, Pennsylvania, in the United States. It is long and flows through Greenwood Township. The stream's
watershed has an area of 13.3 square miles and is located in Greenwood Township, Orange Township, and Mount Pleasant Township. The stream is in the ridge and
valley physiographic province. Its annual load of sediment is . The Kramer Covered Bridge crosses the stream.
</item 31>

<item 32>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 32>

<item 33>
Charleston, South Carolina
The Charleston-North Charleston-Summerville Metropolitan Statistical Area consists of three counties: Charleston, Berkeley, and Dorchester. As of the 2013 U.S.
Census, the metropolitan statistical area had a total population of 712,239 people. North Charleston is the second-largest city in the Charleston-North
Charleston-Summerville Metropolitan Statistical Area and ranks as the third-largest city in the state; Mount Pleasant and Summerville are the next-largest
cities. These cities combined with other incorporated and unincorporated areas along with the city of Charleston form the Charleston-North Charleston Urban Area
with a population of 548,404 as of 2010. The metropolitan statistical area also includes a separate and much smaller urban area within Berkeley County, Moncks
Corner (with a 2000 population of 9,123).
</item 33>

<item 34>
KPSD-FM
KPSD-FM (97.1 FM) is a radio station licensed to Eagle Butte, South Dakota. The station is owned by the South Dakota Bureau of Information and
Telecommunication, and is an affiliate of South Dakota Public Broadcasting's radio network.
</item 34>

<item 35>
Bayville, New Jersey
Bayville is an unincorporated community located within Berkeley Township in Ocean County, New Jersey, United States. The area is served as United States Postal
Service ZIP Code 08721. As of the 2010 United States Census, the population for ZIP Code Tabulation Area (ZCTA) 08721 was 20,512. Central Regional High School
is the local high school for the area.
</item 35>

<item 36>
Upper Town, California
Upper Town is an unincorporated community in Mono County, California. It is located about northeast of Bridgeport, at an elevation of 8061 feet (2457 m).
</item 36>

<item 37>
WUOT
WUOT (91.9 FM) is the National Public Radio member station in Knoxville, Tennessee. Owned by the University of Tennessee, it airs a mix of news, classical music
and jazz, along with programming from NPR, American Public Media and Public Radio International. The station is also broadcast on HD radio. It primarily
features classical music programming, but carries NPR news programs daily, as well as jazz music for ninety minutes every weeknight and all evening on Fridays
and folk music Saturday evenings. Its studios are located in the Communications Building on the UT campus.
</item 37>

<item 38>
Knob Mountain (Pennsylvania)
Knob Mountain (also known as Nob Mountain) is a ridge in the northeastern part of Columbia County, Pennsylvania and parts of Luzerne County, Pennsylvania. Its
elevation is over 1720 feet above sea level. Knob Mountain can be seen from a considerable distance, and is also visible from Bloomsburg. The peak of the
mountain is one of the highest points in Columbia County.
</item 38>

<item 39>
Conway, Pennsylvania
Conway is a borough in Beaver County, Pennsylvania, United States, located along the Ohio River. At the 2010 census, the borough had a total population of
2,176.
</item 39>

<item 40>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 40>

<item 41>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 41>

<item 42>
Isotopes Park
Isotopes Park is a minor league baseball stadium located in Albuquerque, New Mexico and is the home field of the Albuquerque Isotopes of the Pacific Coast
League, the Triple-A affiliate of the Colorado Rockies. The facility was also previously used by the baseball program of the University of New Mexico. The
stadium also hosts New Mexico United, an expansion team in the United Soccer League that began play in 2019.
</item 42>

<item 43>
Kashinka Hollow
Kashinka Hollow is a tributary of East Branch Briar Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through
Briar Creek Township. Its watershed has an area of . The median pH of the stream is 7.565. It has the lowest visual assessment score of any stream in the Briar
Creek watershed. The stream's watershed lies over limestone, shale, siltstone, and mudstone.
</item 43>

<item 44>
Robert Summers (artist)
Robert Temple Summers II, is an American artist, (born August 13, 1940) in Cleburne, Texas. Summers, who works as a painter and sculptor, has created prominent
bronze works displayed in places such as the Texas Ranger Hall of Fame Museum, the Dallas Pioneer Park the Loews Anatole Hotel, Fair Park, Los Angeles
International Airport, and Plano Texas' Baccus Plaza .
</item 44>

<item 45>
Oklahoma, Clearfield County, Pennsylvania
Oklahoma is a census-designated place located in Sandy Township, Clearfield County, in the state of Pennsylvania. As of the 2010 census the population was 782.
It is bordered to the northwest by the city of DuBois.
</item 45>

<item 46>
Southampton
The status of the town was changed by a later charter of Charles I by at once the formal separation from Portsmouth and the recognition of Southampton as a
county, In the charter dated 27 June 1640 the formal title of the town became 'The Town and County of the Town of Southampton'. These charters and Royal Grants,
of which there were many, also set out the governance and regulation of the town and port which remained the 'constitution' of the town until the local
government organisation of the later Victorian period which from about 1888 saw the setting up of County Councils across England and Wales and including
Hampshire County Council who now took on some of the function of Government in Southampton Town. In this regime, The Town and County of the Town of Southampton
also became a county borough with shared responsibility for aspects of local government. On 24 February 1964 the status changed again by a Charter of Elizabeth
II, creating the City and County of the City of Southampton.
</item 46>

<item 47>
Powwow Pond
Powwow Pond is a water body in Rockingham County in southeastern New Hampshire, United States. The outlet of the pond is located in the town of East Kingston,
but most of the lake lies in the town of Kingston. The Powwow River, the outlet of the pond, flows to the Merrimack River in Amesbury, Massachusetts.
</item 47>

<item 48>
Hunts Run
Hunts Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson
Township. Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain
Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, the Morris
association, and the Oquaga association.
</item 48>

<item 49>
Plymouth
Plymouth lies between the River Plym to the east and the River Tamar to the west; both rivers flow into the natural harbour of Plymouth Sound. Since 1967, the
unitary authority of Plymouth has included the, once independent, towns of Plympton and Plymstock which lie along the east of the River Plym. The River Tamar
forms the county boundary between Devon and Cornwall and its estuary forms the Hamoaze on which is sited Devonport Dockyard.
</item 49>

<item 50>
Camdenton, Missouri
Camdenton is a city in Camden County, Missouri, United States. The population was 3,718 at the 2010 census. It is the county seat of Camden County. The city is
enveloped by the Lower Niangua arm of the Lake of the Ozarks and serves as a popular trade point for visitors to the area.
</item 50>

<item 51>
KQSC
KQSC (1530 AM) is a radio station licensed to broadcast from Colorado Springs, Colorado, United States, with a daytime power of 15,000 watts, and can be heard
by day from the outskirts of Denver to the state's border with New Mexico.
</item 51>

<item 52>
Plymouth
Plymouth is the regional television centre of BBC South West. A team of journalists are headquartered at Plymouth for the ITV West Country regional station,
after a merger with ITV West forced ITV Westcountry to close on 16 February 2009. The main local newspapers serving Plymouth are The Herald and Western Morning
News with Radio Plymouth , BBC Radio Devon, Heart South West , and Pirate FM being the main local radio stations.
</item 52>

<item 53>
New Castle Northwest, Pennsylvania
New Castle Northwest is a census-designated place (CDP) in Lawrence County, Pennsylvania, United States. The population was 1,413 at the 2010 census.
</item 53>

<item 54>
Little Crooked Run
Little Crooked Run is a tributary of Tomhicken Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North
Union Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. The
main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pottsville Formation and the main soil is the Hazleton soil.
</item 54>

<item 55>
Bethania, Queensland
Bethania is a suburb of Logan City, Queensland, Australia. It is situated on the main Beenleigh railway line and lies south of the Logan River. The lower lying
areas near the river occasionally suffer floods.
</item 55>

<item 56>
CBC Television
Some stations that broadcast from smaller cities are private affiliates of the CBC, that is, stations which are owned by commercial broadcasters but
predominantly incorporate CBC programming within their schedules. Such stations generally follow the CBC schedule, airing a minimum 40 hours per week of network
programming. However, they may opt out of some CBC programming in order to air locally produced programs, syndicated series or programs purchased from other
broadcasters, such as CTV Two, which do not have a broadcast outlet in the same market. In these cases, the CBC programming being displaced may be broadcast at
a different time than the network, or may not be broadcast on the station at all. Most private affiliates generally opt out of CBC's afternoon schedule and
Thursday night arts programming. Private affiliates carry the 10 p.m. broadcast of The National as a core part of the CBC schedule, but generally omitted the 11
p.m. repeat (which is no longer broadcast). Most private affiliates produce their own local newscasts for a duration of at least 35 minutes. Some of the private
affiliates have begun adding CBC's overnight programming to their schedules since the network began broadcasting 24 hours a day.
</item 56>

<item 57>
Branford Price Millar Library
The Branford Price Millar Library is the library of Portland State University (PSU) in Portland, Oregon, United States. Built in 1968, the academic library was
doubled in size in 1991 and houses over 1 million volumes. The five-story building is located on the school's campus on the South Park Blocks in Downtown
Portland and is the largest academic library in the Portland area.
</item 57>

<item 58>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 58>

<item 59>
WWPT
WWPT (90.3 FM, "Wrecker Radio") is a high school radio station licensed to serve Westport, Connecticut. The station is owned by Staples High School and licensed
to the Westport Board of Education. It airs a high school radio format.
</item 59>

<item 60>
Borough House Plantation
Borough House Plantation, also known as Borough House, Hillcrest Plantation and Anderson Place, is an historic plantation on South Carolina Highway 261, north
of its intersection with U.S. Route 76/US Route 378 in Stateburg, in the High Hills of Santee near Sumter, South Carolina. A National Historic Landmark, the
plantation is noted as the largest assemblage of high-style pisé (rammed earth) structures in the United States. The main house and six buildings on the
plantation were built using this technique, beginning in 1821. The plantation is also notable as the home of Confederate Army General Richard H. Anderson.
</item 60>

<item 61>
Sucha County
The county covers an area of . As of 2006 its total population is 82,045, out of which the population of Sucha Beskidzka is 9,726, that of Maków Podhalański is
5,738, that of Jordanów is 5,112, and the rural population is 61,469.
</item 61>

<item 62>
Somerset
The West Somerset Mineral Railway carried the iron ore from the Brendon Hills to Watchet.
</item 62>

<item 63>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 63>

<item 64>
Briar Creek (Susquehanna River tributary)
Briar Creek is a tributary of the Susquehanna River in Columbia County, Pennsylvania, in the United States. It is in length. The stream has a watershed area of
33.0 square miles. It flows through Briar Creek Township and the borough of Briar Creek. The area near the creek was originally inhabited by the Lenni Lenape
and the Shawanese. European settlers arrived in the 1770s.
</item 64>

<item 65>
Bayview, Humboldt County, California
Bayview (also, Bay View) is a census-designated place (CDP) located adjacent to the City of Eureka in Humboldt County, California, United States. The population
was 2,510 at the 2010 census, up from 2,359 at the 2000 census. Many locals consider this area as part of "Pine Hill."
</item 65>

<item 66>
Colorado Springs, Colorado
Colorado Springs is a home rule municipality that is the largest city by area in Colorado as well as the county seat and the most populous municipality of El
Paso County, Colorado, United States. Colorado Springs is located in the east central portion of the state. It is situated on Fountain Creek and is located 60
miles (97 km) south of the Colorado State Capitol in Denver.
</item 66>

<item 67>
Devil's Courthouse
Devil's Courthouse is a mountain in the Appalachian Mountains of western North Carolina in the United States of America. The mountain is located at the Western
edge of the Pisgah National Forest about 10 miles (16 kilometers) northwest of Brevard and 28 miles (45 kilometers) southwest of Asheville. Located at milepost
422.4 (kilometer 679.8 km) of the Blue Ridge Parkway, the Devil's Courthouse has a moderate/strenuous trail climbing a half mile to its peak where panoramic
views can be seen.
</item 67>

<item 68>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 68>

<item 69>
Sundance Beach
Sundance Beach is a summer village in Alberta, Canada. It is located on the northern shore of Pigeon Lake. Mission Beach is a locality within the summer
village.
</item 69>

<item 70>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 70>

<item 71>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2016, the city's estimated population was
304,442. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.52 million
residents.
</item 71>

<item 72>
Jones Point, New York
Jones Point is a hamlet located in the town of Stony Point in Rockland County in the state of New York, United States. Located north of Tomkins Cove; east of
Bear Mountain State Park; south of Iona Island; and west of the Hudson River. It is directly across the Hudson River from the city of Peekskill and lies at the
foot of Dunderberg Mountain.
</item 72>

<item 73>
WMMW
WMMW (1470 AM) is a radio station licensed to Meriden, Connecticut. broadcasting a talk radio format. WMMW is part of a three station simulcast, along with 610
WSNG, Torrington and the home base, 1360 WDRC (AM), Hartford. The three stations use the slogan "The Talk of Connecticut" featuring a local morning show and
syndicated programs the rest of the day, including Michael Savage. The station is owned by Red Wolf Broadcasting and features programming from Fox News Radio,
Talk Radio Network and Westwood One. The station provides a blend of issue-oriented talk, news and information.
</item 73>

<item 74>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 74>

<item 75>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 75>

<item 76>
Claridon, Marion County, Ohio
Claridon is an unincorporated community in Marion County, Ohio, United States. Claridon is located on Ohio State Route 95, east of Marion, between Marion and
Mt. Gilead. The community is served by River Valley Local School District.
</item 76>

<item 77>
Browns Valley Township, Big Stone County, Minnesota
Browns Valley Township is a township in Big Stone County, Minnesota, United States. The population was 438 as of the 2000 census.
</item 77>

<item 78>
Central Library (Kansas City, Missouri)
The Central Library is the main library of the Kansas City Public Library system, which is located in the Library District of Downtown Kansas City, Missouri,
United States. It is situated at 14 West 10th Street, at the corner of West 10th Street and Baltimore Avenue, across Baltimore Avenue from the Kansas City Club
and up from the New York Life Building. It contains the administration of Kansas City's library system.
</item 78>

<item 79>
Pom-o-sa Heights, Missouri
Pom-o-sa Heights is an unincorporated community in Benton County, Missouri, United States. Pom-o-sa Heights is located on the eastern shore of the Truman
Reservoir, south of Warsaw.
</item 79>

<item 80>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 80>

<item 81>
KPBD
KPBD (89.3 FM) is a defunct American non-commercial educational radio station that was licensed to serve the community of Big Spring, the county seat of Howard
County, Texas. The station's broadcast license was held by Paulino Bernal Evangelism. The station began broadcasting in June 2005 and went dark in May 2009
which led to the cancellation of the station's broadcast license in June 2011.
</item 81>

<item 82>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 82>

<item 83>
Ramapo, New York
Ramapo is a town in Rockland County, New York, United States. It was originally formed as New Hampstead, in 1791, and became Ramapo in 1828. It shares its name
with the Ramapo River. As of the 2010 census, Ramapo had a total population of 126,595. If Ramapo were incorporated as a city, it would be the sixth-largest
city in the state of New York.
</item 83>

<item 84>
Copake Lake, New York
Copake Lake is a community (and census-designated place) in southern Columbia County, New York, United States. The population was 823 at the 2010 census.
</item 84>

<item 85>
Pinckneyville, Illinois
Pinckneyville is a city in and the county seat of Perry County, Illinois, United States. The population was 5,464 at the 2000 census. It is named for Charles
Cotesworth Pinckney, an early American diplomat and presidential candidate.
</item 85>

<item 86>
Quincy, Florida
Quincy is a city in Gadsden County, Florida, United States. The population was 7,972 at the 2010 census, up from 6,982 at the 2000 census. It is the county seat
of Gadsden County. Quincy is part of the Tallahassee, Florida Metropolitan Statistical Area.
</item 86>

<item 87>
KRSU (FM)
KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music
Network", originating from KSJN in Minneapolis/St. Paul.
</item 87>

<item 88>
Fort Mitchell, Kentucky
Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States. The population was 8,207 at the 2010 census.
</item 88>

<item 89>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 89>

<item 90>
North Abington Township, Lackawanna County, Pennsylvania
North Abington Township is a township in Lackawanna County, Pennsylvania, United States. It is located approximately north of Scranton, Pennsylvania, and is
located in the growing suburban area known as the "Abingtons". North Abington is also approximately north of Clarks Summit and borders Waverly Township and
Dalton Borough to the south, as well as Benton Township to the north. The population was 703 at the 2010 census.
</item 90>

<item 91>
Holmes Summit
Holmes Summit is a peak rising to , the highest elevation in the Read Mountains of the Shackleton Range in Antarctica. It was photographed from the air by the
U.S. Navy in 1967 and was surveyed by the British Antarctic Survey in the period 1968–71. In association with the names of geologists grouped in this area, it
was named by the UK Antarctic Place-Names Committee in 1971 after Professor Arthur Holmes, after whom the Holmes Hills in Palmer Land were also named.
</item 91>

<item 92>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 92>

<item 93>
North Bend, Oregon
North Bend is a city in Coos County, Oregon, United States with a population of 9,695 as of the 2010 census. North Bend is surrounded on three sides by Coos
Bay, an S-shaped water inlet and estuary where the Coos River enters Coos Bay and borders the city of Coos Bay to the south. North Bend became an incorporated
city in 1903.
</item 93>

<item 94>
Southampton
Southampton (i/saʊθˈæmptən, -hæmptən/) is the largest city in the ceremonial county of Hampshire on the south coast of England, and is situated 75 miles (121
km) south-west of London and 19 miles (31 km) north-west of Portsmouth. Southampton is a major port and the closest city to the New Forest. It lies at the
northernmost point of Southampton Water at the confluence of the River Test and River Itchen, with the River Hamble joining to the south of the urban area. The
city, which is a unitary authority, has an estimated population of 253,651. The city's name is sometimes abbreviated in writing to "So'ton" or "Soton", and a
resident of Southampton is called a Sotonian.
</item 94>

<item 95>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 95>

<item 96>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 96>

<item 97>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 97>

<item 98>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 98>

<item 99>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 99>

<item 100>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 100>
=== END ITEM id=b829d1e1c0576511 ===
