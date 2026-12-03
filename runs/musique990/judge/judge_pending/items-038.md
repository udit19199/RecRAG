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

This file has 3 items.

=== ITEM id=5d9e38485c4030e1 ===
Gold sentences and facts:
Sentence 0: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 0.0: John C. Petersen was born on November 2, 1842.
  Fact 0.1: John C. Petersen died on July 10, 1887.
  Fact 0.2: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 0.3: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 0.4: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 0.5: John C. Petersen was re-elected the next year as a 'Greenback Democrat' even though he was opposed by a Democrat.
Sentence 1: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 1.0: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin.
  Fact 1.1: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 1.2: Pulaski High School serves students in grades 9 through 12.
  Fact 1.3: The mascot of Pulaski High School is the Red Raider.
Sentence 2: KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music Network", originating from KSJN in Minneapolis/St. Paul.
  Fact 2.0: KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota.
  Fact 2.1: KRSU is owned by Minnesota Public Radio (MPR).
  Fact 2.2: KRSU airs MPR's 'Classical Music Network'.
  Fact 2.3: The Classical Music Network originates from KSJN in Minneapolis/St. Paul.
Sentence 3: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 3.0: Quinn was born in Green Bay, Wisconsin.
  Fact 3.1: Quinn was a realtor.
  Fact 3.2: Quinn served on the Green Bay Common Council.
  Fact 3.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 3.4: Quinn served on the local Board of Education.
  Fact 3.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 3.6: Quinn was a Republican.

Retrieved items:
<item 1>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 1>

<item 2>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 2>

<item 3>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 3>

<item 4>
KOLL
KOLL (106.3 FM, "La Zeta") is a radio station licensed in Lonoke, Arkansas, broadcasting to the Little Rock, Arkansas, area. KOLL airs Regional Mexican music
format. The station's studios are located in West Little Rock, and the transmitter tower is located near Pettus.
</item 4>

<item 5>
KTRP (AM)
KTRP (1450 AM) is a radio station licensed to serve the community of Notus, Idaho, United States. The station is owned by Centro Familiar Cristiano. KTRP is
silent .
</item 5>

<item 6>
WADK
WADK (1540 AM) is a radio station licensed to serve Newport, Rhode Island. The station is owned by 3G Broadcasting, Inc. It airs a News/Talk format, with Jazz
airing each weekend and local high school football and Salve Regina University college football home games during the autumn.
</item 6>

<item 7>
CKSY-FM
CKSY-FM is a radio station located in Chatham-Kent, Ontario. Owned by Blackburn Radio, the station broadcasts an adult contemporary format on 94.3 FM. CKSY is
co-owned with adult-hits station CKUE-FM and country-formatted CFCO-AM-FM.
</item 7>

<item 8>
David, Kentucky
David is an unincorporated community and coal town in Floyd County, Kentucky, United States along County Route 404. Located in the Appalachian Mountains, it
lies approximately southeast of Lexington. The town was named for David L. Francis, president of Princess Elkhorn Coal Company which originally built and owned
the town. It bears the postal ZIP code 41616. The U.S. Census of 2000 recorded a population of 435.
</item 8>

<item 9>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 9>

<item 10>
KAPE
KAPE (1550 AM, "Cape Radio 1550") is an American radio station licensed to serve the community of Cape Girardeau, Missouri. The station is owned by Withers
Broadcasting and the broadcast license is held by Withers Broadcasting Company of Missouri, LLC.
</item 10>

<item 11>
Clay Center Township, Clay County, Kansas
Clay Center Township is a township in Clay County, Kansas, USA. As of the 2000 census, its population was 368.
</item 11>

<item 12>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 12>

<item 13>
CHRW-FM
CHRW-FM is a Canadian radio station, broadcasting at 94.9 FM in London, Ontario. It is licensed as a community-based campus radio station by the Canadian
Radio-television and Telecommunications Commission. The station broadcasts from Room 250 of the University Community Centre of the University of Western
Ontario.
</item 13>

<item 14>
KINT-FM
KINT-FM (93.9 FM) is licensed to serve El Paso, Texas. The station is currently owned by Entravision Communications. The station is airing a format called "La
Suavecita", licensed to El Paso. Its studio facilities are located on North Mesa Street/Highway 20 in northwest El Paso, and its transmitter is located atop the
Franklin Mountains in the El Paso city limits.
</item 14>

<item 15>
Monmouth-Roseville High School
Monmouth-Roseville High School, or MRHS, is a public four-year high school located at 325 West 1st Avenue in Monmouth, Illinois, a city of Warren County,
Illinois, in the Midwestern United States. MRHS is part of Monmouth-Roseville Community Unit School District 238, which also includes Monmouth-Roseville Junior
High School, Central Intermediate School, Harding Primary School, and Lincoln Early Childhood School. The campus is located in Monmouth, IL, 17 miles west of
Galesburg, Illinois, and serves a mixed city, village, and rural residential community. The school is in the Galesburg micropolitan statistical area which
includes all of Knox and Warren counties. The school is located less than 1 mile from Monmouth College.
</item 15>

<item 16>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 16>

<item 17>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 17>

<item 18>
Otis, Kansas
Otis is a city in Rush County, Kansas, United States. As of the 2010 census, the city population was 282.
</item 18>

<item 19>
CKGL
CKGL is a Canadian radio station, which broadcasts at 570 AM in Kitchener, Ontario. The station currently broadcasts a News/Talk format branded on-air as 570
News. The station is owned by Rogers Media.
</item 19>

<item 20>
Arcadia, Tennessee
Arcadia is an unincorporated community located in Sullivan County, Tennessee, just outside Kingsport's eastern city limits. Arcadia, originally known as the
Reedy Creek Settlement, was one of the earliest settlements in present-day Tennessee. Daniel Boone's Wilderness Road ran through this community in 1775. Arcadia
is listed in the National Register of Historical Places which includes the Thomas Fain Plantation. Thomas Fain named his plantation "Arcadia" to which the
surrounding community became known. Arcadia is part of the Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the
Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the Tri-Cities region.
</item 20>

<item 21>
Butler Township, Knox County, Ohio
Butler Township is one of the twenty-two townships of Knox County, Ohio, United States. The 2010 census found 1,171 people in the township.
</item 21>

<item 22>
WHOS
WHOS (800 AM, "The Big Talker") is a radio station licensed to serve Decatur, Alabama, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Capstar TX Limited Partnership. WHOS is one of five stations in the Huntsville, Alabama, market owned by iHeartMedia, Inc.. The
station is also simulcast on WBHP at 1230 AM in Huntsville, a 106.5 FM broadcast translator in Huntsville, and on WQRV-HD2 (HD Radio). Its studios are located
in Madison, Alabama and its transmitter is located in West Decatur, Alabama.
</item 22>

<item 23>
WRLS-FM
WRLS-FM (92.3 FM) is a radio station licensed to serve the community of Hayward, Wisconsin, United States. The station's broadcast license is held by
Vacationland Broadcasting, Inc.
</item 23>

<item 24>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 24>

<item 25>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 25>

<item 26>
KPSD-FM
KPSD-FM (97.1 FM) is a radio station licensed to Eagle Butte, South Dakota. The station is owned by the South Dakota Bureau of Information and
Telecommunication, and is an affiliate of South Dakota Public Broadcasting's radio network.
</item 26>

<item 27>
WHRZ-LP
WHRZ-LP (104.1 FM) also known as The Z, is a non-commercial low-power FM radio station located in Spartanburg, South Carolina. The station is licensed by the
FCC to broadcast with an ERP of 47 watts (.047 kW).
</item 27>

<item 28>
Kentucky Tavern
Kentucky Tavern is a brand of straight bourbon whiskey produced by the Sazerac Company at the Barton Distillery located in Bardstown, Kentucky, who acquired the
brand from United Distillers in 1995. The brand was originally produced and owned by the R. Monarch Distillery (RD #24, 2nd Dist.) of Owensboro, Kentucky, which
entered bankruptcy in 1898 and was purchased by James Thompson in 1901 who renamed the company Glenmore Distillery Company with locations in Owensboro and
Louisville, Kentucky. In 1903 The Kentucky Tavern trademark was first registered. Glenmore proved a successful and durable company, its main brand being
Kentucky Tavern. It is usually produced as an 80 proof liquor, although a 100 proof is also available.
</item 28>

<item 29>
WFGS
WFGS-FM (103.7 FM, "Froggy 103.7") is a radio station located in Murray, Kentucky licensed by the Federal Communications Commission (FCC) and owned by Forever
Communications. The station airs a country music format. Froggy 103.7 is one of the most listened to radio stations in Western Kentucky and Northwest Tennessee
for country music.
</item 29>

<item 30>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 30>

<item 31>
CKHJ
CKHJ is a Canadian radio station in Fredericton, New Brunswick broadcasting at 1260 on the AM dial. The station broadcasts a country music format under the
"Pure Country" branding. The station is owned by Bell Media which also owns sister stations CFXY-FM and CIBX-FM.
</item 31>

<item 32>
Vevay, Indiana
Vevay ( ) is a town located in Jefferson Township, Switzerland County, Indiana, United States, along the Ohio River. It is the county seat of Switzerland
County. The population was 1,683 at the 2010 census.
</item 32>

<item 33>
Stoney Creek Township, Henry County, Indiana
Stoney Creek Township is one of thirteen townships in Henry County, Indiana, United States. As of the 2010 census, its population was 817 and it contained 348
housing units.
</item 33>

<item 34>
Southern Railway routes west of Salisbury
This article describes the history and operation of the railway routes west of Salisbury built by the London and South Western Railway (LSWR) and allied
companies, which ultimately became part of the Southern Railway in the United Kingdom. Salisbury forms a natural boundary between the Southern Railway core
routes in the counties surrounding London, and the long route connecting with the Devon and Cornwall lines.
</item 34>

<item 35>
Ward Township, Randolph County, Indiana
Ward Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 1,109 and it contained 495 housing units.
</item 35>

<item 36>
Greenville County, South Carolina
Greenville County is a county located in the state of South Carolina, in the United States. As of the 2010 census, the population was 451,225, making it the
most populous county in the state. In 2017, the estimated population of the county was 506,837. Its county seat is Greenville. The county is also home to the
Greenville County School District, the largest school system in South Carolina. County government is headquartered at Greenville County Square.
</item 36>

<item 37>
KNCH
KNCH (90.1 FM) is the National Public Radio station for the Concho Valley of west-central Texas. Licensed to San Angelo, it is owned by Texas Tech University
and operated out of Texas Tech's campus in Lubbock. However, it is branded as a separate station.
</item 37>

<item 38>
Rush Center, Kansas
Rush Center is a city in Rush County, Kansas, United States. As of the 2010 census, the city population was 170.
</item 38>

<item 39>
KYSE
KYSE is a Regional Mexican radio station at 94.7 FM in El Paso, Texas, airing the "La Tricolor " format from its owner, Entravision Communications. The station
has been an Alternative Rock station KHRO (Hero 94.7) and Country stations KATM and KSET. Its studio facilities are located on North Mesa Street/Highway 20 in
northwest El Paso, and its transmitter is located atop the Franklin Mountains in the El Paso city limits.
</item 39>

<item 40>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 40>

<item 41>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 41>

<item 42>
KQSC
KQSC (1530 AM) is a radio station licensed to broadcast from Colorado Springs, Colorado, United States, with a daytime power of 15,000 watts, and can be heard
by day from the outskirts of Denver to the state's border with New Mexico.
</item 42>

<item 43>
WRGV
WRGV (107.3 FM) is a radio station licensed to serve the community of Pensacola, Florida, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Clear Channel Broadcasting Licenses, Inc. WRGV broadcasts an urban contemporary music format to the greater Pensacola, Florida,
and Mobile, Alabama, area. Its studios are located located inside the building of unrelated television station WKRG on Broadcast Drive in Mobile, and the
transmitter is near Robertsdale, Alabama.
</item 43>

<item 44>
WZRO-LP
WZRO-LP (93.1 FM) was a radio station formerly licensed to Suwannee, Florida, United States. The station was owned by Suwannee River Fishing Association.
</item 44>

<item 45>
CKNR-FM
CKNR-FM is a Canadian radio station, which broadcasts an adult contemporary format at 94.1 MHz in Elliot Lake, Ontario. The station uses the on-air brand "Moose
FM".
</item 45>

<item 46>
Warren, Kentucky
Warren is an unincorporated community and coal town in Knox County, Kentucky, United States. It was also known as Cumberland Station.
</item 46>

<item 47>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 47>

<item 48>
Fort Mitchell, Kentucky
Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States. The population was 8,207 at the 2010 census.
</item 48>

<item 49>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 49>

<item 50>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 50>

<item 51>
KAGH-FM
KAGH-FM (104.9 FM, "Today's Country 104.9") is a radio station licensed to serve Crossett, Arkansas, United States. The station is owned by Crossett Radio and
licensed to Peggy S. Medlin's Ashley County Broadcasters, Inc.
</item 51>

<item 52>
WXKC
WXKC (99.9 FM, "Classy 100") is a radio station in Erie, Pennsylvania. It plays adult contemporary music and is owned by Cumulus Media.
</item 52>

<item 53>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 53>

<item 54>
Catlettsburg, Tennessee
Catlettsburg is an unincorporated community in Sevier County, Tennessee, United States. It is accessible via Tennessee Route 66 and Tennessee Secondary Primary
Route 338, north of downtown Sevierville.
</item 54>

<item 55>
WRNX
WRNX (100.9 FM) is an American radio station licensed to serve the community of Amherst, Massachusetts. The station is owned by iHeartMedia and the broadcast
license is held by CC Licenses, LLC.
</item 55>

<item 56>
WOLR
WOLR (91.3 FM) is a Christian contemporary music formatted radio station licensed to serve the community of Lake City, Florida, United States. The station's
broadcast license is held by Faith Radio Network, Inc.
</item 56>

<item 57>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 57>

<item 58>
WRNJ
WRNJ (1510 AM) is a radio station in Hackettstown, New Jersey broadcasting an adult contemporary format. The station is owned locally by WRNJ Radio, Inc. and
features programing from ABC News Radio.
</item 58>

<item 59>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 59>

<item 60>
KRSU (FM)
KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music
Network", originating from KSJN in Minneapolis/St. Paul.
</item 60>

<item 61>
CKRD-FM
Owned by Touch Canada Broadcasting (2006) Inc. (the general partner) and 1188011 Alberta Ltd. and Touch Canada Broadcasting Inc. (the limited partners),
carrying on business as Touch Canada Broadcasting Limited Partnership, the station received Canadian Radio-television and Telecommunications Commission on
December 8, 2009.
</item 61>

<item 62>
WKTK
WKTK is a commercial radio station licensed in Crystal River, Florida, broadcasting to the Gainesville–Ocala, Florida area on 98.5 FM.
</item 62>

<item 63>
KPBD
KPBD (89.3 FM) is a defunct American non-commercial educational radio station that was licensed to serve the community of Big Spring, the county seat of Howard
County, Texas. The station's broadcast license was held by Paulino Bernal Evangelism. The station began broadcasting in June 2005 and went dark in May 2009
which led to the cancellation of the station's broadcast license in June 2011.
</item 63>

<item 64>
KQBA
KQBA (107.5 FM, "Outlaw Country") is an American radio station licensed to Los Alamos, New Mexico, and serving the Santa Fe area and northern New Mexico. It is
owned by Hutton Broadcasting and has a country music format.
</item 64>

<item 65>
KABG
KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American
General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and
the transmitter tower is located west of Los Alamos, New Mexico.
</item 65>

<item 66>
WJLU
WJLU is a Christian radio station broadcasting on 89.7 FM, licensed to New Smyrna Beach, Florida, and serving Daytona Beach, Florida, New Smyrna Beach, Florida,
and Deltona, Florida. The station's format consists of Christian contemporary music and Christian talk and teaching. WJLU's programming is also heard on sister
station WJLH 90.3 in Flagler Beach, Florida, and is heard locally on translators in Daytona Beach, Florida, DeLand, Florida, and Deltona, Florida. The station
began broadcasting on October 7, 1989, and had an ERP of 1,000 watts at 200 feet.
</item 66>

<item 67>
WHKP
WHKP is a radio station broadcasting at 1450 on the AM dial in Hendersonville, North Carolina. The call letters stand for Where the Heavens Kiss the Peaks.
</item 67>

<item 68>
WGCK-FM
WGCK-FM is a Contemporary Christian-formatted broadcast radio station licensed to Coeburn, Virginia, serving Dickenson and Wise counties in Virginia and Letcher
County in Kentucky. WGCK-FM is owned and operated by Letcher County Broadcasting, Inc.
</item 68>

<item 69>
WRMN
WRMN (1410 AM) is an American radio station licensed to serve the community of Elgin, Illinois. The station's broadcast license is held by Elgin Community
Broadcasting LLC.
</item 69>

<item 70>
CKVI-FM
CKVI-FM is a Canadian community radio station, owned and operated by Kingston Collegiate and Vocational Institute in Kingston, Ontario. The station broadcasts
at 91.9 on the FM dial, and uses the on-air brand "The Cave". CKVI was the first high school radio station to be granted a broadcasting license by the CRTC.
</item 70>

<item 71>
WXBX
WXBX is an Oldies formatted broadcast radio station (95.3 FM) licensed to Rural Retreat, Virginia, serving the Wytheville and Wythe County, Virginia area. WXBX
is owned and operated by Three Rivers Media Corporation.
</item 71>

<item 72>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 72>

<item 73>
Kent Free Library
During the 2004–06 expansion, the three previous additions to the original Carnegie library were demolished and a new three-story addition was built in their
places while the original Carnegie library was renovated and restored. The addition tripled available space to approximately . During construction, the library
was housed in Kent's University Plaza shopping center. The current building and the renovated Carnegie portion opened on September 26, 2006, 103 years after the
Carnegie library first opened.
</item 73>

<item 74>
Kaunas County
Kaunas County () is one of ten counties of Lithuania. It is in the centre of the country, and its capital is Kaunas. On 1 July 2010, the county administration
was abolished .
</item 74>

<item 75>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 75>

<item 76>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 76>

<item 77>
WFMK
WFMK (99.1 FM) is an adult contemporary radio station licensed to East Lansing, Michigan and serving the Lansing radio market. The station is owned by
Townsquare Media and broadcasts in HD radio.
</item 77>

<item 78>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 78>

<item 79>
South Portsmouth, Kentucky
South Portsmouth is an unincorporated community in Greenup County, Kentucky, United States. South Portsmouth is located on the Ohio River across from
Portsmouth, Ohio and west of South Shore, Kentucky. Kentucky Route 8 passes through the community.
</item 79>

<item 80>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 80>

<item 81>
KMJQ
KMJQ, (Majic 102.1), is an Urban Adult Contemporary-formatted radio station located in Houston, Texas. Owned by Radio One, it is one of the most well-programmed
heritage urban contemporary stations in the U.S. and has a strong listenership repertoire among listeners in Houston. Co-owned with KBXX and KROI, its studios
are located in the Greenway Plaza district, and its 100 kW transmitter is based outside Missouri City, Texas. It is one of the high-ranking stations in Greater
Houston, commanding a Top 5 position according to Arbitron, with KMJQ sometimes reaching number-one on many reports.
</item 81>

<item 82>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 82>

<item 83>
CKMX
CKMX is a Canadian radio station, broadcasting at 1060 AM in Calgary, Alberta owned by Bell Media. The station broadcasts a comedy format branded on-air as
Funny 1060AM. CKMX's studios are located on Centre Street in Eau Claire, while its transmitters are located near Southeast Calgary. At night it can be heard as
far west as Battle Ground, Washington and Snohomish, Washington.
</item 83>

<item 84>
Kirtley, Kentucky
Kirtley is an unincorporated community in Ohio County, Kentucky, United States. Kirtley is located near the Green River in western Ohio County, west-northwest
of Centertown.
</item 84>

<item 85>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 85>

<item 86>
KFGY
KFGY is a commercial radio station licensed to Healdsburg, California, broadcasting to the Santa Rosa, California area on 92.9 FM. Its programming is also
broadcast on translator K300AO at 107.9 MHz, licensed to Santa Rosa.
</item 86>

<item 87>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 87>

<item 88>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 88>

<item 89>
WUOT
WUOT (91.9 FM) is the National Public Radio member station in Knoxville, Tennessee. Owned by the University of Tennessee, it airs a mix of news, classical music
and jazz, along with programming from NPR, American Public Media and Public Radio International. The station is also broadcast on HD radio. It primarily
features classical music programming, but carries NPR news programs daily, as well as jazz music for ninety minutes every weeknight and all evening on Fridays
and folk music Saturday evenings. Its studios are located in the Communications Building on the UT campus.
</item 89>

<item 90>
KELO-FM
KELO-FM (101.9 FM) is a radio station in Sioux Falls, South Dakota, airing an adult contemporary music format. At 92.5 FM, KELO-FM was one of the first FM radio
stations in South Dakota. It broadcasts from KELO-TV's 2000 foot tower. The station is owned by Duey E. Wright, through licensee Midwest Communications, Inc.
</item 90>

<item 91>
Katrineholm
Katrineholm ( ) is a locality and the seat of Katrineholm Municipality, Södermanland County, Sweden with 21,993 inhabitants in 2010. It is located in the inland
of Södermanland and is the third largest urban area in the county after Eskilstuna and county seat Nyköping.
</item 91>

<item 92>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 92>

<item 93>
Stoney Creek Township, Randolph County, Indiana
Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
</item 93>

<item 94>
WYYU
WYYU FM 104.5 ("Mixx 104-5", pronounced "mix one oh four five") is a radio station broadcasting an adult contemporary music format, and licensed to serve
Dalton, Georgia, United States. The station is owned by North Georgia Radio Group, L.P. and features programming from CBS Radio and Westwood One.
</item 94>

<item 95>
WRVF
WRVF (101.5 FM, "101.5 The River") is an American adult contemporary music formatted radio station in Toledo, Ohio, owned by iHeartMedia, Inc. (formerly Clear
Channel Communications). The station boasts a signal that covers most of northwestern Ohio and southeastern Michigan and can be heard well in parts of the
Detroit area. The station is audible as far north as Sterling Heights, Michigan, as far east as Sandusky, Ohio, westward almost to the Indiana state line, and
almost as far south as Lima, Ohio. The 101.5 frequency has featured some form of soft music format for decades, evolving from easy listening into mainstream AC.
</item 95>

<item 96>
University of Kansas
The University of Kansas (KU) is a public research university and the largest in the U.S. state of Kansas. KU branch campuses are located in the towns of
Lawrence, Wichita, Overland Park, Salina, and Kansas City, Kansas, with the main campus located in Lawrence on Mount Oread, the highest location in Lawrence.
Founded March 21, 1865, the university was opened in 1866, under a charter granted by the Kansas State Legislature in 1864 following enabling legislation passed
in 1863 under the Kansas State Constitution, adopted two years after the 1861 admission of the former Kansas Territory as the 34th state into the Union
following a very famous bloody internal civil war known as "Bleeding Kansas" during the 1850s.
</item 96>

<item 97>
CKCW-FM
CKCW-FM is a Canadian radio station broadcasting at 94.5 FM in Moncton, New Brunswick. The station plays a hot adult contemporary format branded as "K94.5" and
is owned by the Maritime Broadcasting System.
</item 97>

<item 98>
WUSH
WUSH is a country music formatted broadcast radio station licensed to Poquoson, Virginia, serving Hampton Roads. WUSH is owned and operated by Sinclair
Telecable, Inc.
</item 98>

<item 99>
KLAG
KLAG (91.7 FM) is a radio station licensed to serve Alamogordo, New Mexico. The station is owned by Educational Media Foundation. It airs an adult contemporary
Christian music format.
</item 99>

<item 100>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 100>
=== END ITEM id=5d9e38485c4030e1 ===

=== ITEM id=a68885f085b7a8b5 ===
Gold sentences and facts:
Sentence 0: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 0.0: The Toungoo dynasty regrouped.
  Fact 0.1: The Toungoo dynasty defeated the Portuguese in 1613.
  Fact 0.2: The Toungoo dynasty defeated Siam in 1614.
  Fact 0.3: The Toungoo dynasty restored a smaller, more manageable kingdom.
  Fact 0.4: The restored Toungoo kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 0.5: The Restored Toungoo kings created a legal and political framework.
  Fact 0.6: The basic features of the Restored Toungoo legal and political framework would continue well into the 19th century.
  Fact 0.7: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 0.8: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 0.9: The Toungoo dynasty's trade and secular administrative reforms built a prosperous economy.
  Fact 0.10: The prosperous economy lasted for more than 80 years.
  Fact 0.11: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 0.12: From the 1720s onward, the kingdom was beset with a nagging rebellion in Lan Na.
  Fact 0.13: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 0.14: Hanthawaddy forces sacked Ava in 1752.
  Fact 0.15: The sacking of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 1: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 1.0: The discovery of new maritime trade routes by Western European states allowed Western European states to avoid the Ottoman trade monopoly.
  Fact 1.1: The Portuguese discovery of the Cape of Good Hope occurred in 1488.
  Fact 1.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean.
  Fact 1.3: The Ottoman-Portuguese naval wars in the Indian Ocean took place throughout the 16th century.
  Fact 1.4: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 1.5: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage.
  Fact 1.6: The Ajuran Empire's new coinage followed the Ottoman pattern.
  Fact 1.7: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 2: Mohinga (, ) is a rice noodle and fish soup from Myanmar and is an essential part of Burmese cuisine. It is considered by many to be the national dish of Myanmar. It is readily available in most parts of the country. In major cities, street hawkers and roadside stalls sell dozens of dishes of mohinga to the locals and passers-by. Usually eaten for breakfast, today the dish is being consumed more and more throughout the day.
  Fact 2.0: Mohinga is a rice noodle and fish soup from Myanmar.
  Fact 2.1: Mohinga is an essential part of Burmese cuisine.
  Fact 2.2: Mohinga is considered by many to be the national dish of Myanmar.
  Fact 2.3: Mohinga is readily available in most parts of Myanmar.
  Fact 2.4: In major cities, street hawkers and roadside stalls sell dozens of dishes of mohinga to locals and passers-by.
  Fact 2.5: Mohinga is usually eaten for breakfast.
  Fact 2.6: Today mohinga is being consumed more and more throughout the day.

Retrieved items:
<item 1>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 1>

<item 2>
Mali
In the late 14th century, the Songhai gradually gained independence from the Mali Empire and expanded, ultimately subsuming the entire eastern portion of the
Mali Empire. The Songhai Empire's eventual collapse was largely the result of a Moroccan invasion in 1591, under the command of Judar Pasha. The fall of the
Songhai Empire marked the end of the region's role as a trading crossroads. Following the establishment of sea routes by the European powers, the trans-Saharan
trade routes lost significance.
</item 2>

<item 3>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 3>

<item 4>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 4>

<item 5>
Coinage of India
The Gupta Empire produced large numbers of gold coins depicting the Gupta kings performing various rituals, as well as silver coins clearly influenced by those
of the earlier Western Satraps by Chandragupta II.
</item 5>

<item 6>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 6>

<item 7>
Mohinga
Mohinga (, ) is a rice noodle and fish soup from Myanmar and is an essential part of Burmese cuisine. It is considered by many to be the national dish of
Myanmar. It is readily available in most parts of the country. In major cities, street hawkers and roadside stalls sell dozens of dishes of mohinga to the
locals and passers-by. Usually eaten for breakfast, today the dish is being consumed more and more throughout the day.
</item 7>

<item 8>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 8>

<item 9>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 9>

<item 10>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 10>
=== END ITEM id=a68885f085b7a8b5 ===

=== ITEM id=345c877c2f75ff83 ===
Gold sentences and facts:
Sentence 0: The flooding of the Nile (Arabic: عيد وفاء النيل ‎, translit. eid wafa al - nayl) has been an important natural cycle in Egypt since ancient times. It is celebrated by Egyptians as an annual holiday for two weeks starting August 15, known as Wafaa El - Nil. It is also celebrated in the Coptic Church by ceremonially throwing a martyr's relic into the river, hence the name, The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba `al - shahīd ‎). Ancient Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
  Fact 0.0: The flooding of the Nile (Arabic: eid wafa al-nayl) has been an important natural cycle in Egypt since ancient times.
  Fact 0.1: The flooding of the Nile is celebrated by Egyptians as an annual holiday for two weeks starting August 15.
  Fact 0.2: The annual holiday celebrating the flooding of the Nile is known as Wafaa El-Nil.
  Fact 0.3: The flooding of the Nile is also celebrated in the Coptic Church by ceremonially throwing a martyr's relic into the river.
  Fact 0.4: The Coptic name for this ceremony is The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba al-shahīd).
  Fact 0.5: Ancient Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
Sentence 1: With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other major cities in the Nile Delta.
  Fact 1.0: Egypt has over 90 million inhabitants.
  Fact 1.1: Egypt is the most populous country in North Africa and the Arab World.
  Fact 1.2: Egypt is the third-most populous country in Africa, after Nigeria and Ethiopia.
  Fact 1.3: Egypt is the fifteenth-most populous country in the world.
  Fact 1.4: The great majority of Egypt's people live near the banks of the Nile River, in an area of about 40,000 square kilometres (15,000 sq mi).
  Fact 1.5: The only arable land in Egypt is found in the area near the banks of the Nile River.
  Fact 1.6: The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely inhabited.
  Fact 1.7: About half of Egypt's residents live in urban areas.
  Fact 1.8: Most urban residents of Egypt are spread across the densely populated centres of greater Cairo, Alexandria and other major cities in the Nile Delta.

Retrieved items:
<item 1>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 1>

<item 2>
Flooding of the Nile
The flooding of the Nile (Arabic: عيد وفاء النيل ‎, translit. eid wafa al - nayl) has been an important natural cycle in Egypt since ancient times. It is
celebrated by Egyptians as an annual holiday for two weeks starting August 15, known as Wafaa El - Nil. It is also celebrated in the Coptic Church by
ceremonially throwing a martyr's relic into the river, hence the name, The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba `al - shahīd ‎). Ancient
Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
</item 2>

<item 3>
Nile
The Nile (Arabic: النيل‎, written as al-Nīl; pronounced as an-Nīl) is a major north-flowing river in northeastern Africa, and is the longest river in Africa and
the disputed longest river in the world (Brazilian government claims that the Amazon River is longer than the Nile). The Nile, which is about 6,650 km (4,130
mi) long, is an "international" river as its drainage basin covers eleven countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the
Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.The river
Nile has two major tributaries, the White Nile and Blue Nile. The White Nile is considered to be the headwaters and primary stream of the Nile itself. The Blue
Nile, however, is the source of most of the water and silt. The White Nile is longer and rises in the Great Lakes region of central Africa, with the most
distant source still undetermined but located in either Rwanda or Burundi.
</item 3>

<item 4>
Egypt
Ethnic Egyptians are by far the largest ethnic group in the country, constituting 91% of the total population. Ethnic minorities include the Abazas, Turks,
Greeks, Bedouin Arab tribes living in the eastern deserts and the Sinai Peninsula, the Berber-speaking Siwis (Amazigh) of the Siwa Oasis, and the Nubian
communities clustered along the Nile. There are also tribal Beja communities concentrated in the south-eastern-most corner of the country, and a number of Dom
clans mostly in the Nile Delta and Faiyum who are progressively becoming assimilated as urbanisation increases.
</item 4>

<item 5>
Nile
The Nile (Arabic: النيل ‎) is a major north - flowing river in northeastern Africa, and is commonly regarded as the longest river in the world, though some
sources cite the Amazon River as the longest. The Nile, which is 6,853 km (4,258 miles) long, is an ``international ''river as its drainage basin covers eleven
countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and
Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.
</item 5>

<item 6>
Nile
The source of the Nile is sometimes considered to be Lake Victoria, but the lake has feeder rivers of considerable size. The Kagera River, which flows into Lake
Victoria near the Tanzanian town of Bukoba, is the longest feeder, although sources do not agree on which is the longest tributary of the Kagera and hence the
most distant source of the Nile itself. It is either the Ruvyironza, which emerges in Bururi Province, Burundi, or the Nyabarongo, which flows from Nyungwe
Forest in Rwanda. The two feeder rivers meet near Rusumo Falls on the Rwanda - Tanzania border.
</item 6>

<item 7>
Egypt
With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and
Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square
kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely
inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other
major cities in the Nile Delta.
</item 7>

<item 8>
Imbaba Bridge
The Imbaba Bridge is a major railway bridge located in Cairo, Egypt across the Nile River. It is located about 935 kilometers downstream from Aswan Dam. Imbaba
Bridge is currently the only railway bridge across the Nile in Cairo. The current version of the bridge was built between 1912 and 1924 by the Belgian firm
Baume-Marpent.
</item 8>

<item 9>
Egypt
Egypt also hosts an unknown number of refugees and asylum seekers, estimated to be between 500,000 and 3 million. There are some 70,000 Palestinian refugees,
and about 150,000 recently arrived Iraqi refugees, but the number of the largest group, the Sudanese, is contested.[nb 1] The once-vibrant and ancient Greek and
Jewish communities in Egypt have almost disappeared, with only a small number remaining in the country, but many Egyptian Jews visit on religious or other
occasions and tourism. Several important Jewish archaeological and historical sites are found in Cairo, Alexandria and other cities.
</item 9>

<item 10>
Ancient Egyptian agriculture
The civilization of Ancient Egypt was indebted to the Nile River and its dependable seasonal flooding. The river's predictability and the fertile soil allowed
the Egyptians to build an empire on the basis of great agricultural wealth. Egyptians are credited as being one of the first groups of people to practice
agriculture on a large scale. This was possible because of the ingenuity of the Egyptians as they developed basin irrigation. Their farming practices allowed
them to grow staple food crops, especially grains such as wheat and barley, and industrial crops, such as flax and papyrus.
</item 10>
=== END ITEM id=345c877c2f75ff83 ===
