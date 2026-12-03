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

=== ITEM id=761e7da349ad21c5 ===
Gold sentences and facts:
Sentence 0: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 0.0: Quinn was born in Green Bay, Wisconsin.
  Fact 0.1: Quinn was a realtor.
  Fact 0.2: Quinn served on the Green Bay Common Council.
  Fact 0.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 0.4: Quinn served on the local Board of Education.
  Fact 0.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 0.6: Quinn was a Republican.
Sentence 1: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 1.0: Pulaski High School is a public high school in Pulaski, Wisconsin.
  Fact 1.1: Pulaski High School is in Brown County, Wisconsin.
  Fact 1.2: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 1.3: Pulaski High School serves students in grades 9 through 12.
  Fact 1.4: The mascot of Pulaski High School is the Red Raider.
Sentence 2: Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus and a wholly owned subsidiary of Oshkosh Corporation. Pierce was acquired by Oshkosh in 1996 and is currently the largest fire apparatus company in the world. The company was founded in 1913 by Humphrey Pierce and his son Dudley as the Pierce Auto Body Works Inc., and concentrated on building custom truck bodies for the Ford Model T. The first production facility was designed in 1917 and enlarged in 1918 by architect Wallace W. DeLong. From the 1960s to the early 1980s, Pierce was primarily known for building custom bodies on commercial and other manufacturer's custom chassis, and was considered an original equipment manufacturer (OEM).
  Fact 2.0: Pierce Manufacturing is an American manufacturer based in Appleton, Wisconsin.
  Fact 2.1: Pierce Manufacturing makes custom fire and rescue apparatus.
  Fact 2.2: Pierce Manufacturing is a wholly owned subsidiary of Oshkosh Corporation.
  Fact 2.3: Oshkosh acquired Pierce Manufacturing in 1996.
  Fact 2.4: Pierce Manufacturing is currently the largest fire apparatus company in the world.
  Fact 2.5: Pierce Manufacturing was founded in 1913 by Humphrey Pierce and his son Dudley.
  Fact 2.6: Pierce Manufacturing was founded as the Pierce Auto Body Works Inc.
  Fact 2.7: The company initially concentrated on building custom truck bodies for the Ford Model T.
  Fact 2.8: The first Pierce production facility was designed in 1917.
  Fact 2.9: The first Pierce production facility was enlarged in 1918 by architect Wallace W. DeLong.
  Fact 2.10: From the 1960s to the early 1980s, Pierce was primarily known for building custom bodies on commercial and other manufacturers' custom chassis.
  Fact 2.11: During that period, Pierce was considered an original equipment manufacturer (OEM).
Sentence 3: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 3.0: John C. Petersen was born on November 2, 1842.
  Fact 3.1: John C. Petersen died on July 10, 1887.
  Fact 3.2: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 3.3: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 3.4: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 3.5: John C. Petersen was re-elected the next year as a 'Greenback Democrat'.
  Fact 3.6: John C. Petersen was re-elected even though he was opposed by a Democrat.

Retrieved items:
<item 1>
Seattle
In 2005, Forbes ranked Seattle as the most expensive American city for buying a house based on the local income levels. In 2013, however, the magazine ranked
Seattle No. 9 on its list of the Best Places for Business and Careers.
</item 1>

<item 2>
Ford Motor Company Assembly Plant
The Ford Richmond Plant, formally the Ford Motor Company Assembly Plant, in Richmond, California, was the largest assembly plant to be built on the West Coast
and its conversion to wartime production during World War II aided the United States' war effort. The plant is part of the Rosie the Riveter/World War II Home
Front National Historical Park and is listed on the National Register of Historic Places. It currently houses the National Park Service visitor center, several
private businesses and the Craneway Pavilion, an event venue.
</item 2>

<item 3>
Plymouth
Plymouth lies between the River Plym to the east and the River Tamar to the west; both rivers flow into the natural harbour of Plymouth Sound. Since 1967, the
unitary authority of Plymouth has included the, once independent, towns of Plympton and Plymstock which lie along the east of the River Plym. The River Tamar
forms the county boundary between Devon and Cornwall and its estuary forms the Hamoaze on which is sited Devonport Dockyard.
</item 3>

<item 4>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 4>

<item 5>
Area codes 715 and 534
North American telephone area codes 715 and 534 are state of Wisconsin area codes covering most of the northern part of the state.
</item 5>

<item 6>
Ramsey Crossing, California
Ramsey Crossing is an unincorporated community in Placer County, California. Ramsey Crossing is located in Long Canyon, north of Devil Peak. It lies at an
elevation of 3681 feet (1122 m).
</item 6>

<item 7>
3M
The 3M Company, formerly known as the Minnesota Mining and Manufacturing Company is an American multinational conglomerate corporation operating in the fields
of industry, worker safety, health care, and consumer goods. The company produces a variety of products, including adhesives, abrasives, laminates, passive fire
protection, personal protective equipment, window films, paint protection films, dental and orthodontic products, electrical & electronic connecting and
insulating materials, medical products, car-care products, electronic circuits, healthcare software and optical films. It is based in Maplewood, Minnesota, a
suburb of St. Paul.
</item 7>

<item 8>
Kremlin, Wisconsin
Kremlin is an unincorporated community located in the town of Pembine, Marinette County, Wisconsin, United States. Kremlin is located on the Canadian National
Railway southeast of Niagara.
</item 8>

<item 9>
Puente Hills Mall
Puente Hills Mall, located in the City of Industry, California, United States, is a major regional shopping center in the San Gabriel Valley region of Los
Angeles County. It is most famous for serving as the filming site for the Twin Pines / Lone Pine Mall for the 1985 movie Back to the Future starring Michael J.
Fox and Christopher Lloyd.
</item 9>

<item 10>
Portland, Oregon
Though much of downtown Portland is relatively flat, the foothills of the Tualatin Mountains, more commonly referred to locally as the ``West Hills '', pierce
through the northwest and southwest reaches of the city. Council Crest Park, commonly thought of as the highest point within city limits, is in the West Hills
and rises to an elevation of 1,073 feet (327 m) The city's actual high point is a little - known and infrequently accessed point (1,180 feet) near Forest Park.
The highest point east of the river is Mt. Tabor, an extinct volcanic cinder cone, which rises to 636 feet (194 m). Nearby Powell Butte and Rocky Butte rise to
614 feet (187 m) and 612 feet (187 m), respectively. To the west of the Tualatin Mountains lies the Oregon Coast Range, and to the east lies the actively
volcanic Cascade Range. On clear days, Mt. Hood and Mt. St. Helens dominate the horizon, while Mt. Adams and Mt. Rainier can also be seen in the distance.
</item 10>

<item 11>
Pierce Manufacturing
Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus and a wholly owned subsidiary of Oshkosh
Corporation. Pierce was acquired by Oshkosh in 1996 and is currently the largest fire apparatus company in the world. The company was founded in 1913 by
Humphrey Pierce and his son Dudley as the Pierce Auto Body Works Inc., and concentrated on building custom truck bodies for the Ford Model T. The first
production facility was designed in 1917 and enlarged in 1918 by architect Wallace W. DeLong. From the 1960s to the early 1980s, Pierce was primarily known for
building custom bodies on commercial and other manufacturer's custom chassis, and was considered an original equipment manufacturer (OEM).
</item 11>

<item 12>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 12>

<item 13>
Ford Motor Company Edgewater Assembly Plant
The Ford Motor Company Edgewater Assembly Plant was located in Edgewater, Bergen County, New Jersey, United States. The factory began operations in 1930 and was
closed in 1955, having been replaced by the Mahwah Assembly plant. The building was built in 1929 and added to the National Register of Historic Places on
September 15, 1983, located at 309 River Road. The building was torn down in 2006 and replaced with a residential development.
</item 13>

<item 14>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 14>

<item 15>
The Pentagon
The Pentagon is the headquarters of the United States Department of Defense, located in Arlington County, Virginia, across the Potomac River from Washington,
D.C. As a symbol of the U.S. military, The Pentagon is often used metonymically to refer to the U.S. Department of Defense.
</item 15>

<item 16>
County of Ravensberg
After the War of the Jülich succession, in the Treaty of Xanten in 1614, the County of Ravensberg came to the Margraviate of Brandenburg, which became the
Kingdom of Prussia in 1701, and was administered within Minden-Ravensberg from 1719–1807, when it was dissolved during the Napoleonic Wars.
</item 16>

<item 17>
Cascade City
Cascade City or Cascade was a Canadian Pacific Railway construction era boom town in the Boundary Country of the West Kootenay region of British Columbia,
Canada. Because of its location near the Canada–United States border, it was also called the "Gateway to the Boundary Country".
</item 17>

<item 18>
Zephyrhills North, Florida
Zephyrhills North is a census-designated place (CDP) in Pasco County, Florida, United States. The population was 2,544 at the 2000 census.
</item 18>

<item 19>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 19>

<item 20>
Market Square (High Point, North Carolina)
Market Square is a furniture showroom complex in High Point, North Carolina, owned by International Market Centers which is the largest building in North
Carolina on the National Register of Historic Places (NRHP), and the sixth largest in the United States. Known also as Tomlinson Chair Manufacturing Company
Complex, it was listed on the NRHP under that name. The former manufacturing complex includes the oldest factory building in the city, and its renovation has
been credited with making High Point a successful furniture exhibition center. A 16-story addition in 1990 is one of the city's tallest buildings.
</item 20>

<item 21>
Minnesota State Capitol
The Minnesota State Capitol is the seat of government for the U.S. state of Minnesota, in its capital city of Saint Paul. It houses the Minnesota Senate,
Minnesota House of Representatives, the office of the Attorney General and the office of the Governor. The building also includes a chamber for the Minnesota
Supreme Court, although court activities usually take place in the neighboring Minnesota Judicial Center.
</item 21>

<item 22>
Naselle, Washington
Naselle is a census-designated place (CDP) in Pacific County, Washington, United States. The population was 419 at the 2010 census. Though very near Columbia
River's estuary, the valley's Naselle River flows west into nearby Willapa Bay and then into the Pacific Ocean. Close about the town lie the evergreen-covered
Willapa Hills. The river's name has been spelled Nasel and Nasal. An early settler along the river called it the Kenebec. The name comes from the Nisal Indians,
a Chinookan tribe formerly residing on the river.
</item 22>

<item 23>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 23>

<item 24>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 24>

<item 25>
New Carrollton, Maryland
New Carrollton is a city located in central Prince George's County, Maryland, in the United States. As of the 2010 U.S. Census, the population was 12,135. New
Carrollton is located east of central Washington, D.C.
</item 25>

<item 26>
Bridge in Clinton Township
Bridge in Clinton Township is a historic Pratt through truss bridge located in Clinton Township, Venango County, Pennsylvania. It was built by the Smith Bridge
Company of Toledo, Ohio in 1887. It measures and crosses the Scrubgrass Creek.
</item 26>

<item 27>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 27>

<item 28>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 28>

<item 29>
Aurora, Waushara County, Wisconsin
Aurora is a town in Waushara County, Wisconsin, United States. The population was 971 at the 2000 census. The unincorporated community of Auroraville is located
in the town, and the city of Berlin is adjacent to the town.
</item 29>

<item 30>
Peggy Littleton
Peggy "Peg" Littleton is the county commissioner for Colorado Springs, Colo., the second-largest city in Colorado and the 41st-largest city in the United
States. Her Commissioner District 5 is a jurisdiction of El Paso County, Colo., the state's most populous county.
</item 30>

<item 31>
Wausaukee (town), Wisconsin
Wausaukee is a town in Marinette County, Wisconsin, United States. The estimated population was 573 in 2011. The Village of Wausaukee is located within the
town. The unincorporated community of Cedarville is located partially in the town.
</item 31>

<item 32>
Aurora Bridge
The Aurora Bridge (officially called the George Washington Memorial Bridge) is a cantilever and truss bridge that carries State Route 99 (Aurora Avenue North)
over the west end of Seattle's Lake Union and connects Queen Anne and Fremont. The bridge is located just east of the Fremont Cut, which itself is spanned by
the Fremont Bridge.
</item 32>

<item 33>
Piping Technology and Products
Piping Technology and Products is a privately owned pipe support manufacturing and engineering company headquartered in Houston, Texas, United States. Its
wholly owned subsidiaries are US Bellows, Sweco Fab, Fronek Anchor/Darling Enterprise, and Pipe Shields. These companies provide pipe supports, expansion
joints, shock and vibration controls, and pre-insulated supports to a variety of industries including LNG, chemical, petrochemical, pulp & paper, and aerospace.
</item 33>

<item 34>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 34>

<item 35>
Capital Bars
Capital Bars plc (formerly known as Break for the Border Group plc) is an Irish leisure company based in Dublin. Its core business is the acquisition,
development and operation of bars, hotels and restaurants, all based in Dublin city centre. Brothers Desmond and Liam O'Dwyer control the company as Joint
Managing Directors. After acquiring Capital Bars in 2001, the O’Dwyers took the company private the following year.
</item 35>

<item 36>
Susie, Washington
Susie is an unincorporated community in Benton County, Washington, United States, located approximately 25 miles southwest of Othello on the Hanford Nuclear
Reservation.
</item 36>

<item 37>
Pike Place Fish Market
The Pike Place Fish Market, founded in 1930, is an open air fish market located in Seattle, Washington's Pike Place Market, at the corner of Pike Street and
Pike Place. It is known for their tradition of fishmongers throwing fish that customers have purchased, before they are wrapped. After nearing bankruptcy in
1986, the fish market owner and employees decided to become "world famous", changing their way of doing business by introducing their flying fish, games, and
customer performances. Four years later, they were featured repeatedly in the national media and television shows. The store is now a popular tourist
destination in Seattle, attracting up to 10,000 daily visitors, and is often billed as world-famous.
</item 37>

<item 38>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 38>

<item 39>
Lancaster Crossing
Lancaster Crossing, also known as Indian Ford, Pecos Crossing, Solomon's Ford, Crossing of the Pecos, Crossing Rio Pecos, Ferry of the Pecos, and Ford Canyon
Crossing, is an historic ford and ferry on the Pecos River, between Crockett County and Pecos County just southeast of Sheffield, Texas. Named after nearby Fort
Lancaster, it is one of the few natural fords on the Pecos River, otherwise known for its steep banks that made crossing difficult.
</item 39>

<item 40>
Finley, Washington
Finley is a census-designated place (CDP) in Benton County, Washington, United States. The population was 6,012 at the 2010 census. It is located to the
southeast of the larger city of Kennewick.
</item 40>

<item 41>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 41>

<item 42>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 42>

<item 43>
Pinckneyville, Illinois
Pinckneyville is a city in and the county seat of Perry County, Illinois, United States. The population was 5,464 at the 2000 census. It is named for Charles
Cotesworth Pinckney, an early American diplomat and presidential candidate.
</item 43>

<item 44>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 44>

<item 45>
Landover, Maryland
Landover is an unincorporated community and census-designated place in Prince George's County, Maryland, United States. Landover is located within very close
proximity to Washington D.C. although it does not directly border Washington D.C. unlike its neighboring communities, Chapel Oaks and Fairmount Heights, which
directly border Washington D.C. and go all the way up to/ touch the Maryland/ D.C. line. As of the 2010 census it had a population of 23,078.
</item 45>

<item 46>
Indianford, Wisconsin
Indianford (also Fosters Ferry, Fulton Center, Indian Ford, Morses Landing) is an unincorporated community located in the town of Fulton in Rock County,
Wisconsin, United States, on the Rock River. The Rock River is dammed at Indianford; this creates Lake Koshkonong upstream from the dam.
</item 46>

<item 47>
Capitan, New Mexico
Capitan is a village in Lincoln County, New Mexico, United States, located north of the Lincoln National Forest between the Capitan and Sacramento Mountains at
an elevation of 6,530 feet (1,990 m). The population was 1,443 at the 2000 census. Capitan was founded in the 1890s and incorporated in 1941.
</item 47>

<item 48>
Esperance, Washington
Esperance is a census-designated place (CDP) in Snohomish County, Washington, United States. Esperance is an enclave of the city of Edmonds, WA. The population
was 3,601 at the 2010 census.
</item 48>

<item 49>
Catherine Creek
Catherine Creek is a creek in northeastern Oregon, United States. A tributary of the Grande Ronde River, it is the second-longest stream in the Grande Ronde
Valley. Originating in the foothills of the Wallowa Mountains, it flows generally northwest through Catherine Creek State Park and the city of Union before
joining the river.
</item 49>

<item 50>
Seaport Centre
Seaport Centre is a high-tech business park located in Redwood City, California, United States, and as of 2007 is one of the largest biotechnology research
complexes in the San Francisco Bay Area.
</item 50>

<item 51>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 51>

<item 52>
Hill, Wisconsin
Hill is a town in Price County, Wisconsin, United States. The population was 364 at the 2000 census. Timms Hill, the highest point in Wisconsin, is located in
the town of Hill.
</item 52>

<item 53>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 53>

<item 54>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 54>

<item 55>
Kennecott, Alaska
Kennecott, also known as Kennicott and Kennecott Mines, is an abandoned mining camp in the Valdez - Cordova Census Area in the U.S. state of Alaska that was the
center of activity for several copper mines. It is located beside the Kennicott Glacier, northeast of Valdez, inside Wrangell - St. Elias National Park and
Preserve. The camp and mines are now a National Historic Landmark District administered by the National Park Service.
</item 55>

<item 56>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 56>

<item 57>
Cannondale Bicycle Corporation
The Cannondale Bicycle Corporation is an American division of Canadian conglomerate Dorel Industries that supplies bicycles. It is headquartered in Wilton,
Connecticut with manufacturing and assembly facilities in China.
</item 57>

<item 58>
Lehigh Valley IronPigs
The Lehigh Valley IronPigs are a professional Minor League Baseball team that plays in the International League. The IronPigs are the Triple-A affiliate of the
Philadelphia Phillies. The team plays their home games at Coca-Cola Park in Allentown, Pennsylvania. Coca-Cola Park, which opened for the start of the IronPigs'
first season in 2008, seats up to 8,100, with a capacity of 10,000, and cost $50.25 million to complete. In 2016, "Forbes" listed the IronPigs as the
fourth-most valuable Minor League Baseball team with a value of $43 million.
</item 58>

<item 59>
Franklin County Regional Airport
Franklin County Regional Airport , formerly known as Chambersburg Municipal Airport, is a general aviation airport located three miles (5 km) north of the
Borough of Chambersburg, in Franklin County, Pennsylvania, USA. The airport is situated approximately 45 miles southwest of Harrisburg.
</item 59>

<item 60>
Birchwood Mall
Birchwood Mall is an enclosed shopping mall located in Fort Gratiot Township, outside the city of Port Huron, Michigan, United States. It is owned and managed
by Brookfield Properties Retail Group, the second-largest mall owner in the United States. The Mall features more than 100 stores, a ten-screen movie theater
run by AMC Theatres, and a food court. JCPenney and Target are the mall's anchor stores, with three vacant anchors last occupied by Carson's, Macy's, and Sears.
The mall is located on 24th Avenue (M-25), north of Interstate 69 (I-69) and I-94.
</item 60>

<item 61>
Miller Brewing Company
The Miller Brewing Company is an American beer brewing company headquartered in Milwaukee, Wisconsin. The company has brewing facilities in Albany, Georgia;
Chippewa Falls, Wisconsin; Fort Worth, Texas; Irwindale, California; Milwaukee, Wisconsin; and Trenton, Ohio. On July 1, 2008, SABMiller formed MillerCoors, a
joint venture with rival Molson Coors to consolidate the production and distribution of its products in the United States, with each parent company's corporate
operations and international operations to remain separate and independent of the joint venture.
</item 61>

<item 62>
Bondary
Bondary is a village in the administrative district of Gmina Michałowo, within Białystok County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Belarus. It lies approximately south-east of Michałowo and south-east of the regional capital Białystok.
</item 62>

<item 63>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 63>

<item 64>
Seattle
Seattle remained the corporate headquarters of Boeing until 2001, when the company separated its headquarters from its major production facilities; the
headquarters were moved to Chicago. The Seattle area is still home to Boeing's Renton narrow-body plant (where the 707, 720, 727, and 757 were assembled, and
the 737 is assembled today) and Everett wide-body plant (assembly plant for the 747, 767, 777, and 787). The company's credit union for employees, BECU, remains
based in the Seattle area, though it is now open to all residents of Washington.
</item 64>

<item 65>
Imperial, Texas
Imperial is a census-designated place (CDP) in Pecos County, Texas, United States. The population was 278 at the 2010 census.
</item 65>

<item 66>
New Castle Northwest, Pennsylvania
New Castle Northwest is a census-designated place (CDP) in Lawrence County, Pennsylvania, United States. The population was 1,413 at the 2010 census.
</item 66>

<item 67>
Francis Scott Key Bridge (Baltimore)
The Francis Scott Key Bridge, also known as the Outer Harbor Bridge or simply the Key Bridge, is a steel arch-shaped continuous through truss bridge spanning
the Patapsco River in Baltimore, Maryland, USA. The main span of is the third longest span of any continuous truss in the world. It is also the longest bridge
in the Baltimore area.
</item 67>

<item 68>
Wipac
Wipac is a British automotive engineering company based in Buckingham. The company resulted from a merger in 1941 of the British subsidiary of the American
Witherbee Igniter Company (Wico) and British spark plug manufacturer Pacy to become the Wico-Pacy in Bletchley before eventually becoming the Wipac brand which
became well known in the UK for car and motorbike accessories including driving lamps and windscreen wiper blades. Wipac moved to Buckingham in 1959 with 500
employees.
</item 68>

<item 69>
College Place, Washington
College Place is a city in Walla Walla County, Washington, United States next to Walla Walla, Washington. The population was 8,765 at the time of the 2010
census.
</item 69>

<item 70>
North Bend, Oregon
North Bend is a city in Coos County, Oregon, United States with a population of 9,695 as of the 2010 census. North Bend is surrounded on three sides by Coos
Bay, an S-shaped water inlet and estuary where the Coos River enters Coos Bay and borders the city of Coos Bay to the south. North Bend became an incorporated
city in 1903.
</item 70>

<item 71>
Pinellas County, Florida
Pinellas County is a county located in the state of Florida. As of the 2010 census, the population was 916,542. The county is part of the Tampa -- St.
Petersburg -- Clearwater, Florida Metropolitan Statistical Area. Clearwater is the county seat, and St. Petersburg is the largest city.
</item 71>

<item 72>
Stockton Springs, Maine
Stockton Springs is a town in Waldo County, Maine, United States. The population was 1,591 at the 2010 census. Stockton Springs is home to Fort Point State Park
and Fort Point Light, both located on Fort Point, a peninsula on Cape Jellison.
</item 72>

<item 73>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 73>

<item 74>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 74>

<item 75>
Shippingport, Pennsylvania
Shippingport is a borough in Beaver County, Pennsylvania, United States, located along the Ohio River. The population was 214 at the 2010 census.
</item 75>

<item 76>
Porcupine, North Dakota
Porcupine is a census-designated place in Sioux County, North Dakota, United States. It lies only a few minutes' drive from the city of Selfridge. The community
includes the headquarters of the Selfridge/Porcupine district.
</item 76>

<item 77>
North Omak, Washington
North Omak is a census-designated place (CDP) in Okanogan County, Washington, United States, north of Omak, Washington. The community is considered to be part
of Greater Omak, and had a population of 688 at the 2010 census.
</item 77>

<item 78>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 78>

<item 79>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 79>

<item 80>
East Ridge High School (Minnesota)
East Ridge High School is one of two public high schools located in Woodbury, Minnesota, United States, the other being Woodbury High School. It is operated by
South Washington County Schools.
</item 80>

<item 81>
Packard Automotive Plant
The Packard plant was opened in 1903 and at the time was considered the most modern automobile manufacturing facility in the world, with skilled craftsmen
involved in over eighty trades. The factory complex closed in 1958, though other businesses operated on the premises or used it for storage until the late
1990s.
</item 81>

<item 82>
Pine Island (Ontario)
Pine Island is an island of Northern Ontario, Canada, in the northwestern portion of Lake Huron, near the mouth of the St. Marys River, which connects Lake
Huron with Lake Superior. It has a mix of year-round and seasonal (cottage) residents. Some of them live near the island; and some of those neighbors live on
other smaller islands nearby. During the night, a nearby lighthouse blinks with an interval of approximately 3 seconds. The lighthouse is located on Matthew's
Island, used seasonally by the Matthew's family. This island is geographically close to St. Joseph Island.
</item 82>

<item 83>
Zilwaukee, Michigan
Zilwaukee is a city in Saginaw County in the U.S. state of Michigan. The 2010 Census places the population at 1,658. The city is adjacent to and was created
from Zilwaukee Township. It is the home of the Zilwaukee Bridge.
</item 83>

<item 84>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2017, the city's estimated population was
309,180. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.6 million
residents.
</item 84>

<item 85>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2016, the city's estimated population was
304,442. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.52 million
residents.
</item 85>

<item 86>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 86>

<item 87>
Hammersley Fork
Hammersley Fork (also known as Hammersley Fork Creek) is a tributary of Kettle Creek in Potter County and Clinton County, Pennsylvania, in the United States. It
is approximately long and flows through Warton Township in Potter County and Leidy Township in Clinton County. The watershed of the stream has an area of . The
main rock formation in the watershed is the Pottsville Formation. A number of bridges cross the stream.
</item 87>

<item 88>
Seattle
In recent years, the city has experienced steady population growth, and has been faced with the issue of accommodating more residents. In 2006, after growing by
4,000 citizens per year for the previous 16 years, regional planners expected the population of Seattle to grow by 200,000 people by 2040. However, former mayor
Greg Nickels supported plans that would increase the population by 60%, or 350,000 people, by 2040 and worked on ways to accommodate this growth while keeping
Seattle's single-family housing zoning laws. The Seattle City Council later voted to relax height limits on buildings in the greater part of Downtown, partly
with the aim to increase residential density in the city centre. As a sign of increasing inner-city growth, the downtown population crested to over 60,000 in
2009, up 77% since 1990.
</item 88>

<item 89>
Pierzchnianka
Pierzchnianka is a village in the administrative district of Gmina Pierzchnica, within Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It
lies approximately east of Pierzchnica and south-east of the regional capital Kielce.
</item 89>

<item 90>
Alpena Power Company
Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and
the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
</item 90>

<item 91>
Nepeuskun, Wisconsin
Nepeuskun, sometimes called Nepeuskin is a town in Winnebago County, Wisconsin, United States. The population was 710 at the 2010 census. The unincorporated
communities of Koro and Rush Lake are located in the town.
</item 91>

<item 92>
Coles Creek (Pennsylvania)
Coles Creek (also known as Cole's Creek) is a tributary of Fishing Creek, in Columbia County, Pennsylvania and Sullivan County, Pennsylvania, in the United
States. It is long and is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form
Fishing Creek. The creek is on the edge of Columbia County and parts of its watershed are in Luzerne County.
</item 92>

<item 93>
Holcomb, Washington
Holcomb is a small unincorporated community on Highway 6 in Pacific County, Washington, United States, about 6 miles southeast of Raymond. It was founded as a
stop on the Northern Pacific Railroad line and named after a company official.
</item 93>

<item 94>
Washington University in St. Louis
Washington University's North Campus and West Campus principally house administrative functions that are not student focused. North Campus lies in St. Louis
City near the Delmar Loop. The University acquired the building and adjacent property in 2004, formerly home to the Angelica Uniform Factory. Several University
administrative departments are located at the North Campus location, including offices for Quadrangle Housing, Accounting and Treasury Services, Parking and
Transportation Services, Army ROTC, and Network Technology Services. The North Campus location also provides off-site storage space for the Performing Arts
Department. Renovations are still ongoing; recent additions to the North Campus space include a small eatery operated by Bon Appétit Management Company, the
University's on-campus food provider, completed during spring semester 2007, as well as the Family Learning Center, operated by Bright Horizons and opened in
September 2010.
</item 94>

<item 95>
Pulaski High School
Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and
Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
</item 95>

<item 96>
Washington (state)
Washington (/ ˈwɒʃɪŋtən / (listen)) is a state in the Pacific Northwest region of the United States. Named after George Washington, the first President of the
United States, the state was made out of the western part of the Washington Territory, which had been ceded by Britain in 1846 in accordance with the Oregon
Treaty in the settlement of the Oregon boundary dispute. It was admitted to the Union as the 42nd state in 1889. Olympia is the state capital. Washington is
sometimes referred to as Washington State or the State of Washington to distinguish it from Washington, D.C., the capital of the U.S., which is often shortened
to Washington.
</item 96>

<item 97>
Elliott Bay
Elliott Bay is a part of the Central Basin region of Puget Sound in the U.S. state of Washington that extends southeastward between West Point in the north and
Alki Point in the south. Seattle was founded on this body of water in the 1850s and has since grown to encompass it completely. The waterway it provides to the
Pacific Ocean has served as a key element of the city's economy, enabling the Port of Seattle to become one of the busiest ports in the United States.
</item 97>

<item 98>
Corus Quay
Corus Quay, originally named First Waterfront Place, is an eight-storey commercial office tower located on a waterfront site in Toronto, Ontario, Canada. The
building is the first major development planned for the East Bayfront district, and completed construction at the foot of Jarvis Street. Corus Quay is Corus
Entertainment's new Toronto headquarters, consolidating its 10 locations and 1,200 employees into one site. The building was being developed by the Toronto
Economic Development Corporation (TEDCO), a city agency. Funding for the project came from TEDCO's equity, city loans and a million contribution from the city
contributed via Waterfront Toronto.
</item 98>

<item 99>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 99>

<item 100>
Central Wisconsin Airport
Central Wisconsin Airport , referred to as "C-Way", is a public airport located southeast of the central business district of Mosinee, in Marathon County,
Wisconsin, United States. It is owned by Marathon County and Portage County. It is included in the Federal Aviation Administration (FAA) National Plan of
Integrated Airport Systems for 2019–2023, in which it is categorized as a non-hub primary commercial service facility. It is the fifth busiest of eight
commercial airports in Wisconsin in terms of passengers served.
</item 100>
=== END ITEM id=761e7da349ad21c5 ===

=== ITEM id=7cced7fba129ae5a ===
Gold sentences and facts:
Sentence 0: Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show. MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
  Fact 0.0: Mila Kunis voices Meg Griffin.
  Fact 0.1: Kunis won the role after auditions and a slight rewrite of the character.
  Fact 0.2: Kunis won the role in part due to her performance on That '70s Show.
  Fact 0.3: MacFarlane called Kunis back after her first audition.
  Fact 0.4: MacFarlane instructed Kunis to speak slower at the callback.
  Fact 0.5: MacFarlane told Kunis to come back another time and enunciate more.
  Fact 0.6: Once Kunis claimed she had it under control, MacFarlane hired her.
  Fact 0.7: Kunis described her character Meg as the scapegoat.
  Fact 0.8: Kunis said Meg gets picked on a lot.
  Fact 0.9: Kunis said Meg is funny.
  Fact 0.10: Kunis said Meg is like the middle child.
  Fact 0.11: Kunis said Meg is constantly in the state of being an awkward 14-year-old.
  Fact 0.12: Kunis said this happens when you are going through puberty and so on.
  Fact 0.13: Kunis said Meg is in a perpetual mode of humiliation.
  Fact 0.14: Kunis said being Meg is fun.
Sentence 1: Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano (ex-fiancé) Nationality American
  Fact 1.0: Meg Griffin is a Family Guy character.
  Fact 1.1: Meg Griffin first appeared in 1998 in the Pilot Pitch of Family Guy (Early version).
  Fact 1.2: Meg Griffin first appeared in Death Has a Shadow (Official version).
  Fact 1.3: Meg Griffin was created by Seth MacFarlane.
  Fact 1.4: Lacey Chabert voiced Meg Griffin in 1999-2000, 2011, and 2012.
  Fact 1.5: Mila Kunis has voiced Meg Griffin from 1999 to the present.
  Fact 1.6: Tara Strong provided the singing voice for Meg Griffin.
  Fact 1.7: Meg Griffin's occupation is high school student.
  Fact 1.8: Meg Griffin's father is Peter Griffin.
  Fact 1.9: Meg Griffin's mother is Lois Griffin.
  Fact 1.10: Meg Griffin's brothers are Chris Griffin and Stewie Griffin.
  Fact 1.11: Meg Griffin's dog is Brian Griffin.
  Fact 1.12: Meg Griffin's ex-fiance is Dr. Michael Milano.
  Fact 1.13: Meg Griffin's nationality is American.

Retrieved items:
<item 1>
The Cleveland Show
Sanaa Lathan voices Donna Tubbs, the wife of Cleveland, stepmother of Cleveland Brown Jr., and mother of Roberta and Rallo Tubbs. In developing the character,
Lathan said that the producers ``wanted her to be educated, but to have some edge. ''Prior to voicing Donna, Lathan had only one other voice credit in a
relatively low - budget film entitled The Golden Blaze. In addition to the show, she also primarily worked as an actress in such films as Alien vs. Predator,
Love & Basketball and The Family That Preys.
</item 1>

<item 2>
List of Family Guy cast members
Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show.
MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she
claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a
lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty
and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
</item 2>

<item 3>
List of The Cleveland Show characters
Various flashbacks give conflicting histories of his speech patterns. He is shown as a more sexual, stupid, and violent character in his new form than he was
originally.
</item 3>

<item 4>
The Cleveland Show
Jason Sudeikis plays Holt Richter, one of Cleveland's drinking buddies with a short stature, and Terry Kimple, one of Cleveland's longtime friends who now works
with him at Waterman Cable. Sudeikis originally began as a recurring cast member, but starting with the episode ``Harder, Better, Faster, Browner '', he was
promoted to a series regular.
</item 4>

<item 5>
Meg Griffin
Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth
MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school
student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano
(ex-fiancé) Nationality American
</item 5>

<item 6>
List of The Cleveland Show characters
Cleveland Brown (voiced by Mike Henry) is the protagonist of the series. He is a heavy - set African - American male who is very polite to everyone and has a
unique laugh. He was formerly one of Peter Griffin's best friends in Family Guy and also owned and ran a deli. In ``Pilot ''he moves to the town of Stoolbend,
Virginia to show his son where he grew up (even though Cleveland was in love with Donna but they were only friends and she did not know it). Eventually
re-sparking his relationship with her, they get married and he and his son move in with her and her two children. Cleveland is usually depicted as exceedingly
gentle and patient, and it is only on rare occasions that he has been known to lose his temper and resort to violence. However, Cleveland gets visibly annoyed
with racist behavior, which sometimes is justified. He often acts as the voice of caution when other characters hatch harebrained schemes. Cleveland's speech is
slow and almost elongated in Family Guy, but in The Cleveland Show his voice has a wide variety. Various flashbacks give conflicting histories of his speech
patterns.
</item 6>

<item 7>
Cleveland Brown
In the earlier seasons of Family Guy, Cleveland frequently appeared alongside his wife Loretta Brown (voiced by Alex Borstein), until their divorce was
portrayed in the Family Guy season 4 episode ``The Cleveland -- Loretta Quagmire ''. The pilot episode of The Cleveland Show depicts Cleveland's farewell to the
familiar characters and settings of Family Guy. The Cleveland Show establishes its setting of Stoolbend, Virginia as Cleveland's childhood home town, and
introduces a new family and set of characters supporting Cleveland as lead. Following The Cleveland Show's cancellation in 2013, Cleveland returned to Family
Guy.
</item 7>

<item 8>
Meg Griffin
Meg made her first appearance on television when Family Guy debuted on Fox on January 31, 1999, with the episode ``Death Has a Shadow ''. Originally voiced by
Lacey Chabert during the first season, she has been voiced by Mila Kunis since season 2, although Chabert returned to voice Meg in Yug Ylimaf and Back to the
Pilot.
</item 8>

<item 9>
The Cleveland Show
Reagan Gomez - Preston plays Roberta Tubbs, the stepdaughter of Cleveland. Gomez has stated that she uses her own voice to portray Roberta, and that she herself
gets mistaken for a fifteen - year - old over the phone ``all the time. ''Before Gomez was cast as Roberta, Nia Long (who co-starred with Lathan in The Best Man
franchise) provided the character's voice during the first thirteen episodes. According to Long, she was replaced because producers decided they wanted an
actress with a younger - sounding voice, given that the character is a teenager.
</item 9>

<item 10>
Meg Griffin
Meg debuted on television when Family Guy debuted on Fox on January 31, 1999, with the episode ``Death Has a Shadow ''. Originally voiced by Lacey Chabert
during the first season, she has been voiced by Mila Kunis since season 2, although Chabert returned to voice Meg in`` Yug Ylimaf'' and ``Back to the Pilot ''.
</item 10>
=== END ITEM id=7cced7fba129ae5a ===
