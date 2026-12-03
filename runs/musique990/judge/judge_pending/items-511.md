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

This file has 2 items.

=== ITEM id=1f0136f2d2e47423 ===
Gold sentences and facts:
Sentence 0: Cedar Springs is an unincorporated community in west Falls County, Texas, United States. It is located on Farm-to-market road #2027.
  Fact 0.0: Cedar Springs is an unincorporated community in west Falls County, Texas, United States.
  Fact 0.1: Cedar Springs is located on Farm-to-market road #2027.
Sentence 1: Located in Bell County, the district extends into a small portion of Falls County. In addition to Troy, the district also serves the unincorporated communities of Pendleton, Belfalls, and Oenaville.
  Fact 1.0: The district is located in Bell County.
  Fact 1.1: The district extends into a small portion of Falls County.
  Fact 1.2: In addition to Troy, the district also serves Pendleton.
  Fact 1.3: In addition to Troy, the district also serves Belfalls.
  Fact 1.4: In addition to Troy, the district also serves Oenaville.
  Fact 1.5: Pendleton, Belfalls, and Oenaville are unincorporated communities.

Retrieved items:
<item 1>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 1>

<item 2>
Linndale, Ohio
Linndale is the smallest village in Cuyahoga County, Ohio, United States. It is landlocked, surrounded by the cities of Cleveland and Brooklyn. According to the
2010 census, the village achieved the second highest growth rate in Cuyahoga County: 53% as the population increased from 117 to 179, although the last house
was built in 1968 and there are only 37 residential addresses.
</item 2>

<item 3>
Correll, Minnesota
Correll is a city in Big Stone County, Minnesota, United States. The population was 34 at the 2010 census. Correll was likely named for a railroad official.
</item 3>

<item 4>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 4>

<item 5>
Rochester Community Schools (Michigan)
Rochester Community Schools District serves Rochester, the majority of both Oakland Township, and Rochester Hills, as well as parts of Orion Township and Auburn
Hills in northeast Oakland County and parts of Shelby Township and Washington Township in northwest Macomb County, in the U.S. state of Michigan. It currently
has upwards of 14,500 students in 21 buildings, all located in Rochester Hills and Oakland Township, Michigan. The Administration Center is located in the city
of Rochester.
</item 5>

<item 6>
Beaverdell
Beaverdell is an unincorporated settlement in the Monashee Country of the Southern Interior of British Columbia, Canada, which lies to the east of the Okanagan
Valley and north of the Boundary Country region. It is located midway along the West Kettle River between Kelowna and Rock Creek along British Columbia Highway
33.
</item 6>

<item 7>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 7>

<item 8>
Peggy Littleton
Peggy "Peg" Littleton is the county commissioner for Colorado Springs, Colo., the second-largest city in Colorado and the 41st-largest city in the United
States. Her Commissioner District 5 is a jurisdiction of El Paso County, Colo., the state's most populous county.
</item 8>

<item 9>
Blooming Grove, Ohio
Blooming Grove is an unincorporated community in northeastern North Bloomfield Township, Morrow County, Ohio, United States. The community is located at the
junction of State Route 97 and Morrow County Road 20. The nearest city is Galion, Ohio, located to the northwest. Mount Gilead, the county seat of Morrow
County, is located southwest of Blooming Grove on State Route 61.
</item 9>

<item 10>
Sleen
Sleen is a village in Drenthe, Netherlands of about 2500 people. Sleen has been inhabited for centuries. Much ancient history can be found in the area,
particularly in the forests (which are planted, though). At birth and during the Republiek der Zeven Verenigde Nederlanden (Republic of the Seven United
Netherlands (1581–1795)). Sleen became the capital of one of the six “dingspels” (administrative areas) of Drenthe. When Drenthe was recognised as a province,
Sleen became a municipality capital, before it merged into the municipality of Coevorden.
</item 10>

<item 11>
Stoney Creek Township, Henry County, Indiana
Stoney Creek Township is one of thirteen townships in Henry County, Indiana, United States. As of the 2010 census, its population was 817 and it contained 348
housing units.
</item 11>

<item 12>
Indianford, Wisconsin
Indianford (also Fosters Ferry, Fulton Center, Indian Ford, Morses Landing) is an unincorporated community located in the town of Fulton in Rock County,
Wisconsin, United States, on the Rock River. The Rock River is dammed at Indianford; this creates Lake Koshkonong upstream from the dam.
</item 12>

<item 13>
Sno*Drift
Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally
America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering
both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
</item 13>

<item 14>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 14>

<item 15>
Oklahoma, Clearfield County, Pennsylvania
Oklahoma is a census-designated place located in Sandy Township, Clearfield County, in the state of Pennsylvania. As of the 2010 census the population was 782.
It is bordered to the northwest by the city of DuBois.
</item 15>

<item 16>
Miller Township, Knox County, Ohio
Miller Township is one of the twenty-two townships of Knox County, Ohio, United States. The 2010 census found 1,006 people in the township.
</item 16>

<item 17>
List of counties in Maine
This is a list of the sixteen counties in the U.S. state of Maine. Before statehood, Maine was officially part of the state of Massachusetts and was called the
District of Maine. Maine was granted statehood on March 15, 1820 as part of the Missouri Compromise. Nine of the sixteen counties had their borders defined
while Maine was still part of Massachusetts, and hence are older than the state itself. Even after 1820, the exact location of the northern border of Maine was
disputed with Britain, until the question was settled and the northern counties signed their final official form, the Webster - Ashburton Treaty, signed in
1842. Almost all of Aroostook County was disputed land until the treaty was signed.
</item 17>

<item 18>
Little Muncy Creek
Little Muncy Creek has its source in Davidson Township in Sullivan County, then flows south in Jordan Township in Lycoming County. It then flows west into
Franklin Township and the village of Lairdsville, running parallel to Pennsylvania Route 118 here. Further west it enters Moreland Township and passes the
village of Opp, before entering Muncy Creek Township, where it flows into Muncy Creek just west of the village of Clarkstown. Other streams feeding Little Muncy
Creek include Marsh Run, Beaver Run, Laurel Run, Big Run, German Run, and Little Indian Run.
</item 18>

<item 19>
George W. Childs Recreation Site
The George W. Childs Recreation Site is a former Pennsylvania state park that is the site of a number of cascade waterfalls along Dingmans Creek; it has been
part of the Delaware Water Gap National Recreation Area since 1983. It is located in Dingmans Ferry in Delaware Township, Pike County, Pennsylvania and is named
for the late newspaper publisher George William Childs, whose widow deeded the land to the Commonwealth of Pennsylvania in 1912. The site contains three main
waterfalls: Factory Falls, Fulmer Falls and Deer Leap Falls and is a few miles upstream from Dingmans Falls and Silverthread Falls.
</item 19>

<item 20>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 20>

<item 21>
Sauk Rapids Regional Bridge
The Sauk Rapids Regional Bridge is a bridge spanning the Mississippi River in the U. S. city of Sauk Rapids, Minnesota. Construction began on September 26,
2005; the bridge was completed in September 2007 and opened to traffic on October 23, 2007. The official dedication and ribbon-cutting ceremony took place on
November 16, 2007. The bridge replaced the former Sauk Rapids Bridge, located a short distance downriver, which was demolished in the fall and winter of
2007-2008.
</item 21>

<item 22>
Troy Independent School District
Located in Bell County, the district extends into a small portion of Falls County. In addition to Troy, the district also serves the unincorporated communities
of Pendleton, Belfalls, and Oenaville.
</item 22>

<item 23>
Zeevang
Zeevang () is a former municipality in northwestern Netherlands, in the province of North Holland. Since 2016, Zeevang has been part of the municipality of
Edam-Volendam.
</item 23>

<item 24>
Browns Valley Township, Big Stone County, Minnesota
Browns Valley Township is a township in Big Stone County, Minnesota, United States. The population was 438 as of the 2000 census.
</item 24>

<item 25>
Mud Run (Green Creek tributary)
Mud Run is a tributary of Green Creek in Columbia County, Pennsylvania, in the United States. It is long and flows through Greenwood Township. The stream's
watershed has an area of 13.3 square miles and is located in Greenwood Township, Orange Township, and Mount Pleasant Township. The stream is in the ridge and
valley physiographic province. Its annual load of sediment is . The Kramer Covered Bridge crosses the stream.
</item 25>

<item 26>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 26>

<item 27>
Lake of Bays
Lake of Bays is a township within the District Municipality of Muskoka, Ontario, Canada. The township, situated north of Toronto, is named after the Lake of
Bays. During the 2016 census, the township had a population of 3,167 and encompassed of land.
</item 27>

<item 28>
Herbert Henry Dow High School
Herbert Henry Dow High School is a public high school located in Midland, Michigan. The school, a part of Midland Public Schools, is a National Blue Ribbon
School of Excellence and in 2008 was named one of the top 20 High Schools in Michigan in a study commissioned by US News & World Report.
</item 28>

<item 29>
East Ridge High School (Minnesota)
East Ridge High School is one of two public high schools located in Woodbury, Minnesota, United States, the other being Woodbury High School. It is operated by
South Washington County Schools.
</item 29>

<item 30>
Catherine Creek
Catherine Creek is a creek in northeastern Oregon, United States. A tributary of the Grande Ronde River, it is the second-longest stream in the Grande Ronde
Valley. Originating in the foothills of the Wallowa Mountains, it flows generally northwest through Catherine Creek State Park and the city of Union before
joining the river.
</item 30>

<item 31>
Canyon, Texas
Canyon is a city in, and the county seat of, Randall County, Texas, United States. The population was 13,303 at the 2010 census. It is part of the Amarillo,
Texas, metropolitan statistical area. Canyon is the home of West Texas A&M University and Panhandle–Plains Historical Museum, and the world-famous outdoor
musical drama "Texas".
</item 31>

<item 32>
Spring Lake, Alberta
Spring Lake, originally named Edmonton Beach, is a village in central Alberta, Canada. It is located on the eastern shore of Spring Lake, approximately and west
of the cities of Spruce Grove and Edmonton respectively. Hasse Lake is located southwest of Spring Lake. It was known as the Summer Village of Edmonton Beach
from 1959 to 1999.
</item 32>

<item 33>
E Township, Maine
E is an unincorporated township located in Aroostook County, Maine, United States. It is part of the Central Aroostook Unorganized Territory and borders the
towns of Blaine to the east and Westfield to the north. As of the 1990 census, when it was still organized as a plantation, E Plantation had 64 residents.
However, in 1990 its residents decided to disorganize the community and give up control to the state in an effort to reduce taxes. K–12 education for the
community is provided by Maine School Administrative District 42, which also serves neighboring Blaine and Mars Hill. However, because E Plantation withdrew
from the school district following its disorganization, its students are tuitioned.
</item 33>

<item 34>
Camp Defiance
The new camp, named Camp Defiance, was established December 17. Camp Defiance was located on the south side of Mine Creek and just barely inside the Kansas
border.
</item 34>

<item 35>
Cedar Springs, Texas
Cedar Springs is an unincorporated community in west Falls County, Texas, United States. It is located on Farm-to-market road #2027.
</item 35>

<item 36>
Eramosa Karst
The Eramosa Karst is a provincially significant Earth Science Area of Natural and Scientific Interest in Ontario, Canada, located in Stoney Creek, a constituent
community of the City of Hamilton, and immediately south of the Niagara Escarpment.
</item 36>

<item 37>
Candlewick Lake, Illinois
Candlewick Lake is an unincorporated, gated community in Boone County, Illinois, United States. Candlewick Lake is located between Poplar Grove and Timberlane;
the community includes a lake with the same name. It is part of the Rockford, Illinois Metropolitan Statistical Area.
</item 37>

<item 38>
Coles Creek (Pennsylvania)
Coles Creek (also known as Cole's Creek) is a tributary of Fishing Creek, in Columbia County, Pennsylvania and Sullivan County, Pennsylvania, in the United
States. It is long and is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form
Fishing Creek. The creek is on the edge of Columbia County and parts of its watershed are in Luzerne County.
</item 38>

<item 39>
Central Wisconsin Airport
Central Wisconsin Airport , referred to as "C-Way", is a public airport located southeast of the central business district of Mosinee, in Marathon County,
Wisconsin, United States. It is owned by Marathon County and Portage County. It is included in the Federal Aviation Administration (FAA) National Plan of
Integrated Airport Systems for 2019–2023, in which it is categorized as a non-hub primary commercial service facility. It is the fifth busiest of eight
commercial airports in Wisconsin in terms of passengers served.
</item 39>

<item 40>
West Branch Run
West Branch Run (also known as West Branch Little Fishing Creek ) is a tributary of Little Fishing Creek in Lycoming County and Columbia County, in
Pennsylvania, in the United States. It is approximately long and flows through Jordan Township, Lycoming County and . The area of the stream's watershed is .
The stream's only named tributary is Shingle Run. West Branch Run flows through a valley known as California Hollow, which is listed as a "locally significant
site" on the Columbia County Natural Areas Inventory. The Shoemaker Covered Bridge also crosses the stream, as does at least one other bridge in Lycoming
County.
</item 40>

<item 41>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 41>

<item 42>
Pelican Rapids, Manitoba
Pelican Rapids is a community in the Canadian province of Manitoba. The Shoal River 65A Indian Reserve is adjacent to the community and is home to some members
of the Sapotaweyak Cree Nation.
</item 42>

<item 43>
Nemadji State Forest
The Nemadji State Forest is a state forest located primarily in Pine County, Minnesota. A small portion of the forest extends into neighboring Carlton County.
The eastern perimeter of the forest borders the state of Wisconsin. It is managed by the Minnesota Department of Natural Resources. Gray wolves, white-tailed
deer, and eagles are present in the forest.
</item 43>

<item 44>
Bedard Aspen Provincial Park
Bedard Aspen Provincial Park is a provincial park in British Columbia, Canada, located in the Cornwall Hills to the west of Cache Creek-Ashcroft in that
province's Thompson Country region. The valley of Hat Creek is to its west.
</item 44>

<item 45>
Calamus, Wisconsin
Calamus is a town in Dodge County, Wisconsin, United States. The population was 1,005 at the 2000 census. The unincorporated community of South Beaver Dam is
located in the town. The unincorporated community of Lost Lake is also located partially in the town.
</item 45>

<item 46>
Cold Brook Dam
Cold Brook Dam is a dam in Fall River County, South Dakota in the southwestern part of the state, south of the Black Hills.
</item 46>

<item 47>
Almond Township, Big Stone County, Minnesota
Almond Township is a township in Big Stone County, Minnesota, United States. The population was 190 as of the 2000 census. Almond Township was organized in
1880.
</item 47>

<item 48>
Ann Arbor, Michigan
The Ann Arbor News, owned by the Michigan-based Booth Newspapers chain, is the major daily newspaper serving Ann Arbor and the rest of Washtenaw County. The
newspaper ended its 174-year print run in 2009, due to economic difficulties. It was replaced by AnnArbor.com, but returned to a limited print publication under
its former name in 2013. Another Ann Arbor-based publication that has ceased production was the Ann Arbor Paper, a free monthly. Ann Arbor has been said to be
the first significant city to lose its only daily paper. The Ann Arbor Chronicle, an online newspaper, covered local news, including meetings of the library
board, county commission, and DDA until September 3, 2014.
</item 48>

<item 49>
Silver Lake (Harrisville, New Hampshire)
Silver Lake is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Harrisville and Nelson. Water from Silver
Lake flows via Minnewawa Brook and The Branch to the Ashuelot River, a tributary of the Connecticut River.
</item 49>

<item 50>
Dow City, Iowa
Dow City is a city in Crawford County, Iowa, United States, along the Boyer River. The population was 510 at the 2010 census.
</item 50>

<item 51>
Wysox Creek
Wysox Creek is a tributary of the Susquehanna River in Bradford County, Pennsylvania, in the United States. It is approximately long and flows through Windham
Township, Orwell Township, Rome Township, and Wysox Township. It is possible to canoe on part of the creek's length.
</item 51>

<item 52>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 52>

<item 53>
Wedington Woods, Arkansas
Wedington Woods is an unincorporated community in Litteral Township, Washington County, Arkansas, United States. It is located west of Fayetteville, north of
Wedington Drive. A small grass airport exists named Wedington Woods Airport.
</item 53>

<item 54>
Briar Creek (Susquehanna River tributary)
Briar Creek is a tributary of the Susquehanna River in Columbia County, Pennsylvania, in the United States. It is in length. The stream has a watershed area of
33.0 square miles. It flows through Briar Creek Township and the borough of Briar Creek. The area near the creek was originally inhabited by the Lenni Lenape
and the Shawanese. European settlers arrived in the 1770s.
</item 54>

<item 55>
Clear Springs, Texas
Clear Springs is a historic settlement in Guadalupe County, Texas, United States. It is part of the San Antonio Metropolitan Statistical Area. It shares its
name with the nearby Clear Springs Air Force Base.
</item 55>

<item 56>
Stevensville, Michigan
Stevensville is a village in Berrien County in the U.S. state of Michigan. The village lies within Lincoln Township. The population was 1,142 at the 2010
census.
</item 56>

<item 57>
Pine Island (Ontario)
Pine Island is an island of Northern Ontario, Canada, in the northwestern portion of Lake Huron, near the mouth of the St. Marys River, which connects Lake
Huron with Lake Superior. It has a mix of year-round and seasonal (cottage) residents. Some of them live near the island; and some of those neighbors live on
other smaller islands nearby. During the night, a nearby lighthouse blinks with an interval of approximately 3 seconds. The lighthouse is located on Matthew's
Island, used seasonally by the Matthew's family. This island is geographically close to St. Joseph Island.
</item 57>

<item 58>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 58>

<item 59>
Baranya County
The county lies in southern Hungary, on the border with Croatia. The River Drava forms part of its southern border, and the River Danube its eastern border. It
shares borders with the Hungarian counties Somogy, Tolna, and Bács-Kiskun. The capital of Baranya county is Pécs.
</item 59>

<item 60>
Schermer
Schermer is a former municipality in the Netherlands, in the province of North Holland. The name came from ""skir mere"", which means "bright lake" (ref.
Groenedijk, 2000). Since 2015 it has been a part of Alkmaar.
</item 60>

<item 61>
WNWZ
WNWZ (1410 AM, "Magic 104.9") is a radio station broadcasting an urban adult contemporary format, licensed to Grand Rapids, Michigan.
</item 61>

<item 62>
Arbor Creek, Saskatoon
Arbor Creek is a primarily residential neighbourhood located in northeast Saskatoon, Saskatchewan, Canada. It is mostly made up of low-density single detached
dwellings. As of 2006, the area is home to 4,654 residents. The neighbourhood is considered a high-income area, with an average family income of $99,631, an
average dwelling value of $327,262 and a home ownership rate of 92.5%.
</item 62>

<item 63>
West DeLand, Florida
West DeLand is a census-designated place (CDP) in Volusia County, Florida, United States. The population was 3,535 at the 2010 census.
</item 63>

<item 64>
Cascade City
Cascade City or Cascade was a Canadian Pacific Railway construction era boom town in the Boundary Country of the West Kootenay region of British Columbia,
Canada. Because of its location near the Canada–United States border, it was also called the "Gateway to the Boundary Country".
</item 64>

<item 65>
Clay Center Township, Clay County, Kansas
Clay Center Township is a township in Clay County, Kansas, USA. As of the 2000 census, its population was 368.
</item 65>

<item 66>
Pagan Creek Dike
Pagan Creek Dike is a historic causeway located at Lewes, Sussex County, Delaware. It is about 700 feet long, nine to ten feet wide at the top, constructed of
clay and loam piled atop a sand footing, which rests on marsh mud. In some places, the dike still rises about two feet above the level of the adjacent marsh. It
is dated to the mid- to late-17th century, and is one of the oldest surviving road structures in Delaware. It was apparently built by the Dutch settlers to
connect the Dutch West India Company fort with the hinterland beyond Pagan Creek.
</item 66>

<item 67>
Silver Lake (Madison, New Hampshire)
Silver Lake is a water body located in Carroll County in eastern New Hampshire, United States, in the town of Madison. The village of Silver Lake within Madison
lies at the north end of the lake. Water from Silver Lake flows via the West Branch, through the Ossipee Pine Barrens to Ossipee Lake and ultimately to the Saco
River in Maine.
</item 67>

<item 68>
Branch Brook Park
Branch Brook Park is a county park of Essex County, New Jersey in the United States, located in the North Ward of Newark, between the neighborhoods of Forest
Hill and Roseville. A portion of the park is also located within the Township of Belleville. At , Branch Brook Park is the largest public park in the city of
Newark. The park is noted for the largest collection of cherry blossom trees in the United States, having over 5,000 in more than eighteen different varieties
collectively called Cherryblossomland, as well as its spectacular Cherry Blossom Festival each April.
</item 68>

<item 69>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 69>

<item 70>
Fort Kent (CDP), Maine
Fort Kent is a census-designated place (CDP) that comprises the main village in the town of Fort Kent in Aroostook County, Maine. In 2010 Fort Kent's population
was 2,488 of 4,097 for the entire town.
</item 70>

<item 71>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 71>

<item 72>
List of Cedar Cove episodes
Cedar Cove is an American drama television series on the Hallmark Channel that began on July 20, 2013. Based on author Debbie Macomber's book series of the same
name, Cedar Cove focuses on Municipal Court Judge Olivia Lockhart's professional and personal life. It is the network's first - ever original, scripted series.
During the course of the series, 36 episodes of Cedar Cove aired over three seasons.
</item 72>

<item 73>
Wausaukee (town), Wisconsin
Wausaukee is a town in Marinette County, Wisconsin, United States. The estimated population was 573 in 2011. The Village of Wausaukee is located within the
town. The unincorporated community of Cedarville is located partially in the town.
</item 73>

<item 74>
North Holland
The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of
North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
</item 74>

<item 75>
Woodland Beach, Delaware
Woodland Beach is an unincorporated community in Kent County, Delaware, United States. Woodland Beach is along the Delaware Bay east of Smyrna at the eastern
terminus of Delaware Route 6. The Woodland Beach Wildlife Area is located in Woodland Beach.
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
Esperance, Washington
Esperance is a census-designated place (CDP) in Snohomish County, Washington, United States. Esperance is an enclave of the city of Edmonds, WA. The population
was 3,601 at the 2010 census.
</item 77>

<item 78>
Cayuga, New York
Cayuga is a village in Cayuga County, New York, United States. The population was 549 at the 2010 census. The village derives its name from the indigenous
Cayuga people and the lake named after them.
</item 78>

<item 79>
Stoney Creek Township, Randolph County, Indiana
Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
</item 79>

<item 80>
Colorado Springs, Colorado
Colorado Springs is a home rule municipality that is the largest city by area in Colorado as well as the county seat and the most populous municipality of El
Paso County, Colorado, United States. Colorado Springs is located in the east central portion of the state. It is situated on Fountain Creek and is located 60
miles (97 km) south of the Colorado State Capitol in Denver.
</item 80>

<item 81>
Zilwaukee, Michigan
Zilwaukee is a city in Saginaw County in the U.S. state of Michigan. The 2010 Census places the population at 1,658. The city is adjacent to and was created
from Zilwaukee Township. It is the home of the Zilwaukee Bridge.
</item 81>

<item 82>
Birchwood Mall
Birchwood Mall is an enclosed shopping mall located in Fort Gratiot Township, outside the city of Port Huron, Michigan, United States. It is owned and managed
by Brookfield Properties Retail Group, the second-largest mall owner in the United States. The Mall features more than 100 stores, a ten-screen movie theater
run by AMC Theatres, and a food court. JCPenney and Target are the mall's anchor stores, with three vacant anchors last occupied by Carson's, Macy's, and Sears.
The mall is located on 24th Avenue (M-25), north of Interstate 69 (I-69) and I-94.
</item 82>

<item 83>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 83>

<item 84>
Fremont Municipal Airport (Michigan)
Fremont Municipal Airport is a city-owned public-use airport located three nautical miles (6 km) southwest of the central business district of Fremont, a city
in Newaygo County, Michigan, United States. The airport in uncontrolled, and is used for general aviation purposes. Additionally, skydiving and ultralight
activity is conducted at the field. It is included in the Federal Aviation Administration (FAA) National Plan of Integrated Airport Systems for 2017–2021, in
which it is categorized as a local general aviation facility.
</item 84>

<item 85>
Richhill Township, Greene County, Pennsylvania
Richhill Township is a township in Greene County, Pennsylvania, United States. The population was 896 at the 2010 census, down from 1,062 at the 2000 census.
Ryerson Station State Park is a Pennsylvania state park on Duke Lake in the township.
</item 85>

<item 86>
Moross House
The Moross House is a house located at 1460 East Jefferson Avenue in Detroit, Michigan. It is one of the oldest surviving brick house in the city; it was
designated a Michigan State Historic Site in 1971 and listed on the National Register of Historic Places in 1972.
</item 86>

<item 87>
Sleepy Eye Creek
Sleepy Eye Creek is a tributary of the Cottonwood River of Minnesota, the United States. Via the Cottonwood River, its water flows to the Minnesota River and
eventually the Mississippi River.
</item 87>

<item 88>
Claridon, Marion County, Ohio
Claridon is an unincorporated community in Marion County, Ohio, United States. Claridon is located on Ohio State Route 95, east of Marion, between Marion and
Mt. Gilead. The community is served by River Valley Local School District.
</item 88>

<item 89>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 89>

<item 90>
Lancaster Crossing
Lancaster Crossing, also known as Indian Ford, Pecos Crossing, Solomon's Ford, Crossing of the Pecos, Crossing Rio Pecos, Ferry of the Pecos, and Ford Canyon
Crossing, is an historic ford and ferry on the Pecos River, between Crockett County and Pecos County just southeast of Sheffield, Texas. Named after nearby Fort
Lancaster, it is one of the few natural fords on the Pecos River, otherwise known for its steep banks that made crossing difficult.
</item 90>

<item 91>
River Valley High School (Michigan)
River Valley High School is the high school for the River Valley School District located in Three Oaks, Michigan, United States. River Valley High School houses
grades 6-12.
</item 91>

<item 92>
Black Lake (Michigan)
Black Lake is located in Cheboygan and Presque Isle counties in northern Michigan, United States. With a surface area of , it is the seventh largest inland lake
in Michigan. The largest body of water in the Black River watershed, it drains through the Lower Black and Cheboygan rivers into Lake Huron. Black Lake is a
summer destination for many families from the suburban Detroit area and from other nearby states as well as residents of the neighboring town of Onaway.
</item 92>

<item 93>
Stockton Springs, Maine
Stockton Springs is a town in Waldo County, Maine, United States. The population was 1,591 at the 2010 census. Stockton Springs is home to Fort Point State Park
and Fort Point Light, both located on Fort Point, a peninsula on Cape Jellison.
</item 93>

<item 94>
Bridge in Clinton Township
Bridge in Clinton Township is a historic Pratt through truss bridge located in Clinton Township, Venango County, Pennsylvania. It was built by the Smith Bridge
Company of Toledo, Ohio in 1887. It measures and crosses the Scrubgrass Creek.
</item 94>

<item 95>
Hammersley Fork
Hammersley Fork (also known as Hammersley Fork Creek) is a tributary of Kettle Creek in Potter County and Clinton County, Pennsylvania, in the United States. It
is approximately long and flows through Warton Township in Potter County and Leidy Township in Clinton County. The watershed of the stream has an area of . The
main rock formation in the watershed is the Pottsville Formation. A number of bridges cross the stream.
</item 95>

<item 96>
Orenco Woods Nature Park
Orenco Woods Nature Park is a park located in Hillsboro, Oregon, United States. The site was formerly nine-hole Orenco Woods Golf Course in the Orenco
neighborhood owned by the Hillsboro Elks. The eastern edge is bounded by Cornelius Pass Road and the tracks for the MAX Blue Line form the northern boundary.
Rock Creek flows through the site between Orchard Park upstream and Noble Woods Park downstream, with the Rock Creek Trail planned to connect all three parks.
</item 96>

<item 97>
Senica District
Senica District ("okres Senica") is a district in the Trnava Region of western Slovakia. The district is relatively rich in natural resources oil, gas, lignite.
It is industrial district, in the late period had been established here new industrial facilities. Senica District in its present borders had been established
in 1996. Administrative, cultural and economic center is its seat and largest town Senica. In Senica District is located spa Smrdáky and of cultural importance
is also basilica in Šaštín.
</item 97>

<item 98>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 98>

<item 99>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 99>

<item 100>
Ypsilanti Courier
The Ypsilanti Courier is a weekly newspaper based in Ypsilanti, Michigan. The Ypsilanti Courier is part of Heritage Newspapers, a conglomerate of weekly
newspapers in Washtenaw County owned by 21st Century Media, part of Digital First Media. The newspaper provides news, life, sports and entertainment news from
Ypsilanti and Washtenaw County, Michigan.
</item 100>
=== END ITEM id=1f0136f2d2e47423 ===

=== ITEM id=d36ad5083560d0a7 ===
Gold sentences and facts:
Sentence 0: The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving secretary of the Italian Communist Party).
  Fact 0.0: The Kuybyshev Dam and Hydroelectric Station was built on the Volga River in the 1950s.
  Fact 0.1: The construction of the Kuybyshev Dam and Hydroelectric Station created the Kuybyshev Reservoir.
  Fact 0.2: The Kuybyshev Reservoir covered the existing location of the city.
  Fact 0.3: The city was completely rebuilt on a new site.
  Fact 0.4: In 1964, the city was renamed Tolyatti.
  Fact 0.5: Tolyatti was named after Palmiro Togliatti.
  Fact 0.6: Palmiro Togliatti was the longest-serving secretary of the Italian Communist Party.
Sentence 1: Ravil Velimukhamedovich Aryapov (; born February 1, 1948 in Stavropol, now Tolyatti) is a Russian professional football coach and a former player. As of July 2009, he is an assistant coach with the reserve team of FC Krylia Sovetov Samara.
  Fact 1.0: Ravil Velimukhamedovich Aryapov was born on February 1, 1948.
  Fact 1.1: Ravil Velimukhamedovich Aryapov was born in Stavropol, now Tolyatti.
  Fact 1.2: Ravil Velimukhamedovich Aryapov is a Russian professional football coach.
  Fact 1.3: Ravil Velimukhamedovich Aryapov is a former football player.
  Fact 1.4: As of July 2009, Ravil Velimukhamedovich Aryapov is an assistant coach with the reserve team of FC Krylia Sovetov Samara.

Retrieved items:
<item 1>
Richard Ravitch
Richard Ravitch (born July 7, 1933) is an American politician and businessman who served as Lieutenant Governor of New York from 2009 to 2010. He was appointed
to the position in July 2009 by New York Governor David Paterson. A native of New York City, he earned a law degree from Yale Law School and has worked in his
family's real estate development business, a number of government and government-appointed positions, including with the New York State Urban Development
Corporation and Metropolitan Transportation Authority, and in private industry, including tenures as chairman of the Bowery Savings Bank and as the chief owner
representative in labor negotiations for Major League Baseball.
</item 1>

<item 2>
Yaroslavl
Yaroslavl () is a city and the administrative center of Yaroslavl Oblast, Russia, located northeast of Moscow. The historic part of the city, a World Heritage
Site, is located at the confluence of the Volga and the Kotorosl Rivers. It is one of the Golden Ring cities, a group of historic cities northeast of Moscow
that have played an important role in Russian history. In 2010, the city had a population of 591,486.
</item 2>

<item 3>
Ural Rakhimov
Ural Murtazovich Rakhimov (; , "Räximov Ural Mortaza ulı") (born December 13, 1961) is a Russian businessman of Bashkir ethnicity. Rakhimov is the 191st richest
man in Russia with a net worth of US$500 million as of 2011.
</item 3>

<item 4>
Vladimir Rapoport
Vladimir Abramovich Rapoport (; 6 November 1907, Vitebsk – 17 June 1975, Moscow) was a Soviet cinematographer. Vladimir Rapoport received the Stalin Prize four
times: in 1942, 1946, 1949, 1951 and the USSR State Prize in 1971.
</item 4>

<item 5>
Tolyatti
The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing
location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving
secretary of the Italian Communist Party).
</item 5>

<item 6>
David Chavchavadze
Prince David Chavchavadze (May 20, 1924 – October 5, 2014) was an American author and a former Central Intelligence Agency (CIA) officer of Georgian-Russian
origin.
</item 6>

<item 7>
Ravil Aryapov
Ravil Velimukhamedovich Aryapov (; born February 1, 1948 in Stavropol, now Tolyatti) is a Russian professional football coach and a former player. As of July
2009, he is an assistant coach with the reserve team of FC Krylia Sovetov Samara.
</item 7>

<item 8>
Qara Qarayev (Baku Metro)
Qara Qarayev is a Baku Metro station. It was opened on November 6, 1972. It was previously called Avrora and is named after Qara Qarayev.
</item 8>

<item 9>
Graph query row:
place: Tolyatti
relationship: RELATED_TO
fact: None
role: None
relationship_detail: None
person: Palmiro Togliatti
</item 9>

<item 10>
Alek Rapoport
Alek Rapoport (November 24, 1933, Kharkiv, Ukraine SSR – February 4, 1997, San Francisco) was a Russian Nonconformist artist, art theorist and teacher.
</item 10>
=== END ITEM id=d36ad5083560d0a7 ===
