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

=== ITEM id=f46efda8d251ab9e ===
Gold sentences and facts:
Sentence 0: Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England Book Awards in 1997.
  Fact 0.0: Berg was born in Saint Paul, Minnesota, USA.
  Fact 0.1: Berg lived in Boston prior to her residence in Chicago.
  Fact 0.2: Berg studied English at the University of Minnesota, but later ended up with a nursing degree.
  Fact 0.3: Berg's writing career started when she won an essay contest in "Parents" magazine.
  Fact 0.4: Berg's debut novel was in 1993.
  Fact 0.5: Since her debut novel, Berg's novels have sold in large numbers.
  Fact 0.6: Berg's novels have received several awards and nominations.
  Fact 0.7: Some critics have tagged Berg's novels as sentimental.
  Fact 0.8: Berg won the New England Book Awards in 1997.
Sentence 1: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 1.0: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River.
  Fact 1.1: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 1.2: Minneapolis is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls.
  Fact 1.3: Many of Minneapolis's water features are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 1.4: Minneapolis was once the world's flour milling capital and a hub for timber.
  Fact 1.5: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 1.6: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 1.7: The Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 1.8: Minneapolis is categorized as a global city as an integral link to the global economy.
Sentence 2: Newgate School is a post-secondary non-profit vocational-technical school for residents of Minneapolis and Saint Paul, Minnesota and the surrounding area. Newgate provides tuition-free automotive vocational training and technical career placement opportunities for low income adults. It offers professional automotive technical certification in three areas: Auto-body Repair, Auto mechanics and Detailing. Graduates are qualified to work as career apprentices in the auto services industry. Newgate’s practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings or for whom English is a second language. In 1981, Newgate pioneered the concept of using the sales of car donations as the single funding source for the school, thereby eliminating the dependence on tax-based government funding for support. Newgate began its Wheels for Women Program in 1996. Donated cars are repaired by the students and provided at no cost to single moms referred by social service agencies like the Jeremiah Program or Lutheran Social Services. Newgate provides approximately 50 cars per year through the Wheels program. In 2004, with bonds financed by the City of Minneapolis, the school constructed a new modern training facility and expanded its Auto Mechanics Training program.
  Fact 2.0: Newgate School is a post-secondary non-profit vocational-technical school for residents of Minneapolis and Saint Paul, Minnesota and the surrounding area.
  Fact 2.1: Newgate provides tuition-free automotive vocational training and technical career placement opportunities for low income adults.
  Fact 2.2: Newgate offers professional automotive technical certification in three areas: Auto-body Repair, Auto mechanics and Detailing.
  Fact 2.3: Graduates of Newgate are qualified to work as career apprentices in the auto services industry.
  Fact 2.4: Newgate's practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings or for whom English is a second language.
  Fact 2.5: In 1981, Newgate pioneered the concept of using the sales of car donations as the single funding source for the school.
  Fact 2.6: Newgate's use of car donation sales eliminated the dependence on tax-based government funding for support.
  Fact 2.7: Newgate began its Wheels for Women Program in 1996.
  Fact 2.8: Donated cars are repaired by Newgate students and provided at no cost to single moms referred by social service agencies like the Jeremiah Program or Lutheran Social Services.
  Fact 2.9: Newgate provides approximately 50 cars per year through the Wheels program.
  Fact 2.10: In 2004, with bonds financed by the City of Minneapolis, Newgate constructed a new modern training facility.
  Fact 2.11: In 2004, Newgate expanded its Auto Mechanics Training program.
Sentence 3: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 3.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent, second only to the Hudson Bay drainage system.
  Fact 3.1: The Mississippi River flows entirely in the United States, although its drainage basin reaches into Canada.
  Fact 3.2: The Mississippi River rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 3.3: The Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains.
  Fact 3.4: The Mississippi ranks as the fourth-longest and fifteenth-largest river in the world by discharge.
  Fact 3.5: The Mississippi River either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.

Retrieved items:
<item 1>
New York City
New York City is supplied with drinking water by the protected Catskill Mountains watershed. As a result of the watershed's integrity and undisturbed natural
water filtration system, New York is one of only four major cities in the United States the majority of whose drinking water is pure enough not to require
purification by water treatment plants. The Croton Watershed north of the city is undergoing construction of a US$3.2 billion water purification plant to
augment New York City's water supply by an estimated 290 million gallons daily, representing a greater than 20% addition to the city's current availability of
water. The ongoing expansion of New York City Water Tunnel No. 3, an integral part of the New York City water supply system, is the largest capital construction
project in the city's history.
</item 1>

<item 2>
Montclair-Boonton Line
The Montclair-Boonton Line is a commuter rail line of New Jersey Transit Rail Operations in the United States. It is part of the Hoboken Division. The line is a
consolidation of three individual lines: the former Delaware, Lackawanna & Western Railroad's Montclair Branch, which ran from Hoboken Terminal to Bay Street,
Montclair; the Erie Railroad's Greenwood Lake Division (segment from Montclair to Mountain View-Wayne), which originally ran from the Erie's Jersey City
Terminal to Greenwood Lake, NY; and the former Lackawanna Boonton Line, which ran from Hoboken to Hackettstown, New Jersey. The Montclair-Boonton line was
formed when the Montclair Connection opened on September 30, 2002. The line serves 28 active rail stations in New Jersey along with New York Pennsylvania
Station. It crosses through six counties, serving six stations in the township of Montclair, two in the town of Bloomfield, and one in the city of Newark.
</item 2>

<item 3>
Wallagaraugh River
The Wallagaraugh River is a perennial river of the Genoa River catchment, with its headwaters located in the South Coast region of New South Wales and its lower
reaches located in the East Gippsland region of Victoria, Australia.
</item 3>

<item 4>
Philadelphia
Historically, Philadelphia sourced its water by the Fairmount Water Works, the nation's first major urban water supply system. In 1909, Water Works was
decommissioned as the city transitioned to modern sand filtration methods. Today, the Philadelphia Water Department (PWD) provides drinking water, wastewater
collection, and stormwater services for Philadelphia, as well as surrounding counties. PWD draws about 57 percent of its drinking water from the Delaware River
and the balance from the Schuylkill River. The public wastewater system consists of three water pollution control plants, 21 pumping stations, and about 3,657
miles of sewers. A 2007 investigation by the Environmental Protection Agency found elevated levels of Iodine-131 in the city's potable water.[citation needed]
In 2012, the EPA's readings discovered that the city had the highest readings of I-131 in the nation. The city campaigned against an Associated Press report
that the high levels of I-131 were the results of local gas drilling in the Upper Delaware River.[citation needed]
</item 4>

<item 5>
Branch Brook Park
Branch Brook Park is a county park of Essex County, New Jersey in the United States, located in the North Ward of Newark, between the neighborhoods of Forest
Hill and Roseville. A portion of the park is also located within the Township of Belleville. At , Branch Brook Park is the largest public park in the city of
Newark. The park is noted for the largest collection of cherry blossom trees in the United States, having over 5,000 in more than eighteen different varieties
collectively called Cherryblossomland, as well as its spectacular Cherry Blossom Festival each April.
</item 5>

<item 6>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 6>

<item 7>
Shark River Inlet
The Shark River Inlet is an inlet that connects the Atlantic Ocean with the Shark River, located entirely in Monmouth County, New Jersey, United States. The
Shark River Inlet acts as a border between the towns of Belmar and Avon-by-the-Sea at the Atlantic Ocean. The Shark River Inlet is the only river inlet
exclusively in Monmouth County that drains directly into the Atlantic Ocean; the Shrewsbury and Navesink rivers drain into Sandy Hook Bay (part of the much
larger Lower New York Bay), and the Manasquan River is shared with Ocean County.
</item 7>

<item 8>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 8>

<item 9>
Store Lungegårdsvannet
Store Lungegårdsvannet is a bay located in the city and municipality of Bergen in Hordaland county, Norway. The bay separates the city centre, located in the
borough of Bergenhus, from the southern boroughs of the city, Årstad, Fana, and Ytrebygda. The bay is situated at the end of the Puddefjorden.
</item 9>

<item 10>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 10>

<item 11>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 11>

<item 12>
Delaware Route 404
Delaware Route 404 (DE 404) is a major state highway in Sussex County, Delaware that spans the width of the state. DE 404's western terminus is at the Maryland
border northwest of Bridgeville, where it continues as Maryland Route 404 (MD 404), and its eastern terminus is at the Five Points intersection with U.S. Route
9 (US 9), DE 1, and US 9 Business (US 9 Bus.). The route passes through rural areas as well as the towns of Bridgeville and Georgetown. DE 404 runs concurrent
with DE 18 from east of Bridgeville to Georgetown and with US 9 from Georgetown to Five Points. DE 404 has a business route, DE 404 Bus., that passes through
Bridgeville and a truck route, DE 404 Truck, that bypasses Georgetown. DE 404, along with MD 404, serves as a major route connecting the Chesapeake Bay Bridge
and the Baltimore-Washington Metropolitan Area with the Delaware Beaches.
</item 12>

<item 13>
Montclair-Boonton Line
Trains along the Montclair-Boonton Line heading eastward usually originate at Hackettstown, Mount Olive, Lake Hopatcong, Dover, or Montclair State University,
bound for either Hoboken Terminal or New York Penn Station.
</item 13>

<item 14>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 14>

<item 15>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 15>

<item 16>
Frozen Run
Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township.
The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of
the watershed are impaired due to siltation. The stream has several unnamed tributaries.
</item 16>

<item 17>
Delaware Memorial Bridge
The Delaware Memorial Bridge is a twin suspension bridge crossing the Delaware River. The toll bridges carry Interstate 295 and U.S. Route 40 between Delaware
and New Jersey. The bridge was designed by the firm known today as HNTB with consulting help from engineer Othmar Ammann, whose other designs include the Walt
Whitman Bridge (which is similar in appearance, except for the fact that it is a single span) and Verrazzano-Narrows Bridge. It is also one of only two
crossings of the Delaware River with both U.S. Highway and Interstate Highway designations, the other being the Benjamin Franklin Bridge.
</item 17>

<item 18>
Ford Motor Company Edgewater Assembly Plant
The Ford Motor Company Edgewater Assembly Plant was located in Edgewater, Bergen County, New Jersey, United States. The factory began operations in 1930 and was
closed in 1955, having been replaced by the Mahwah Assembly plant. The building was built in 1929 and added to the National Register of Historic Places on
September 15, 1983, located at 309 River Road. The building was torn down in 2006 and replaced with a residential development.
</item 18>

<item 19>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 19>

<item 20>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 20>
=== END ITEM id=f46efda8d251ab9e ===

=== ITEM id=c17970a6a2889de5 ===
Gold sentences and facts:
Sentence 0: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 0.0: Charleston lost the status of state capital to Columbia in 1786.
  Fact 0.1: Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 0.2: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 0.3: The cotton gin made short-staple cotton profitable.
  Fact 0.4: Short-staple cotton was more easily grown in the upland areas.
  Fact 0.5: Cotton quickly became South Carolina's major export commodity.
  Fact 0.6: The Piedmont region was developed into cotton plantations.
  Fact 0.7: The sea islands and Lowcountry were already devoted to cotton plantations.
  Fact 0.8: Slaves were the primary labor force within Charleston.
  Fact 0.9: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.
Sentence 1: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 1.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 1.1: The population of Forest Acres was 10,361 at the 2010 census.
  Fact 1.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 2: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 2.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 2.1: WWNQ serves the Columbia, South Carolina market.
  Fact 2.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 2.3: WWNQ broadcasts a country music format.
  Fact 2.4: WWNQ's format is branded as 94.3 The Dude.
Sentence 3: By 1736, there were 100 houses and as many as 450 settlers in the new town. The settlers were primarily French and German speaking Swiss Protestants from Neuchâtel and Geneva. At its peak the town likely had fewer than 600 residents. But the settlement suffered from disease and an unhealthy atmosphere. The settlers also had difficulties due to overlapping land grants. Over the next few decades many of them moved on to other towns in South Carolina, or the newly developing Georgia.
  Fact 3.0: By 1736, there were 100 houses in the new town.
  Fact 3.1: By 1736, there were as many as 450 settlers in the new town.
  Fact 3.2: The settlers were primarily French and German speaking Swiss Protestants.
  Fact 3.3: The settlers came from Neuchâtel and Geneva.
  Fact 3.4: At its peak, the town likely had fewer than 600 residents.
  Fact 3.5: The settlement suffered from disease and an unhealthy atmosphere.
  Fact 3.6: The settlers had difficulties due to overlapping land grants.
  Fact 3.7: Over the next few decades, many settlers moved on to other towns in South Carolina.
  Fact 3.8: Over the next few decades, many settlers moved on to the newly developing Georgia.

Retrieved items:
<item 1>
Pleasant Hill, Nevada County, Arkansas
Pleasant Hill is an unincorporated community in Nevada County, Arkansas, United States. Pleasant Hill is located on Arkansas Highway 19, north-northwest of
Prescott.
</item 1>

<item 2>
Pinckneyville, Illinois
Pinckneyville is a city in and the county seat of Perry County, Illinois, United States. The population was 5,464 at the 2000 census. It is named for Charles
Cotesworth Pinckney, an early American diplomat and presidential candidate.
</item 2>

<item 3>
Shippingport, Pennsylvania
Shippingport is a borough in Beaver County, Pennsylvania, United States, located along the Ohio River. The population was 214 at the 2010 census.
</item 3>

<item 4>
Conway, Pennsylvania
Conway is a borough in Beaver County, Pennsylvania, United States, located along the Ohio River. At the 2010 census, the borough had a total population of
2,176.
</item 4>

<item 5>
Carroll Lee Cropper Bridge
The Carroll Lee Cropper Bridge is a continuous steel arch-shaped truss bridge over the Ohio River between Indiana and Kentucky. Built in 1977, the four-lane
arched truss span provides a western Ohio River crossing for the Interstate 275 beltway around the Cincinnati area. The section of Interstate 275 on the Cropper
bridge is the only Interstate highway in the Cincinnati, Ohio area that goes between Indiana and Kentucky. The bridge is the only highway bridge crossing for
west of the Cincinnati downtown area. The Markland Locks and Dam, which carries Indiana State Road 101 and Kentucky Route 1039, is south and west of the Cropper
Bridge.
</item 5>

<item 6>
Proctorville, Ohio
Proctorville is a village in Lawrence County, Ohio, United States, along the Ohio River. The population was 574 at the 2010 census. The East End Bridge connects
Proctorville to Huntington, West Virginia across the Ohio River.
</item 6>

<item 7>
Pine Mountain State Resort Park
Pine Mountain State Resort Park is a Kentucky state park located in Bell County, Kentucky, United States. The park opened in 1924 as Kentucky's first state
park. Each spring, the park hosts the annual Kentucky Mountain Laurel Festival, as it has since 1933. A portion of the park is also a legally dedicated nature
preserve by the Office of Kentucky Nature Preserves.
</item 7>

<item 8>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 8>

<item 9>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 9>

<item 10>
David, Kentucky
David is an unincorporated community and coal town in Floyd County, Kentucky, United States along County Route 404. Located in the Appalachian Mountains, it
lies approximately southeast of Lexington. The town was named for David L. Francis, president of Princess Elkhorn Coal Company which originally built and owned
the town. It bears the postal ZIP code 41616. The U.S. Census of 2000 recorded a population of 435.
</item 10>

<item 11>
Kirtley, Kentucky
Kirtley is an unincorporated community in Ohio County, Kentucky, United States. Kirtley is located near the Green River in western Ohio County, west-northwest
of Centertown.
</item 11>

<item 12>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 12>

<item 13>
Fort Mitchell, Kentucky
Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States. The population was 8,207 at the 2010 census.
</item 13>

<item 14>
South Portsmouth, Kentucky
South Portsmouth is an unincorporated community in Greenup County, Kentucky, United States. South Portsmouth is located on the Ohio River across from
Portsmouth, Ohio and west of South Shore, Kentucky. Kentucky Route 8 passes through the community.
</item 14>

<item 15>
Purrysburg, South Carolina
By 1736, there were 100 houses and as many as 450 settlers in the new town. The settlers were primarily French and German speaking Swiss Protestants from
Neuchâtel and Geneva. At its peak the town likely had fewer than 600 residents. But the settlement suffered from disease and an unhealthy atmosphere. The
settlers also had difficulties due to overlapping land grants. Over the next few decades many of them moved on to other towns in South Carolina, or the newly
developing Georgia.
</item 15>

<item 16>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 16>

<item 17>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 17>

<item 18>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 18>

<item 19>
Warren, Kentucky
Warren is an unincorporated community and coal town in Knox County, Kentucky, United States. It was also known as Cumberland Station.
</item 19>

<item 20>
Lancaster Crossing
Lancaster Crossing, also known as Indian Ford, Pecos Crossing, Solomon's Ford, Crossing of the Pecos, Crossing Rio Pecos, Ferry of the Pecos, and Ford Canyon
Crossing, is an historic ford and ferry on the Pecos River, between Crockett County and Pecos County just southeast of Sheffield, Texas. Named after nearby Fort
Lancaster, it is one of the few natural fords on the Pecos River, otherwise known for its steep banks that made crossing difficult.
</item 20>
=== END ITEM id=c17970a6a2889de5 ===

=== ITEM id=e57b0ee06247b611 ===
Gold sentences and facts:
Sentence 0: "Grievous Bodily Harm" grossed $82,267 at the box office in Australia. However it did sell to American company Fries Entertainment for over $1 million.
  Fact 0.0: Grievous Bodily Harm grossed $82,267 at the box office in Australia.
  Fact 0.1: Grievous Bodily Harm did sell to the American company Fries Entertainment.
  Fact 0.2: Grievous Bodily Harm sold to Fries Entertainment for over $1 million.
Sentence 1: The Things They Carried (1990) is a collection of linked short stories by American novelist Tim O'Brien, about a platoon of American soldiers fighting on the ground in the Vietnam War. His third book about the war, it is based upon his experiences as a soldier in the 23rd Infantry Division.
  Fact 1.0: The Things They Carried (1990) is a collection of linked short stories by American novelist Tim O'Brien.
  Fact 1.1: The Things They Carried is about a platoon of American soldiers fighting on the ground in the Vietnam War.
  Fact 1.2: The Things They Carried is the third book by Tim O'Brien about the war.
  Fact 1.3: The Things They Carried is based upon Tim O'Brien's experiences as a soldier in the 23rd Infantry Division.
Sentence 2: In 1964 compulsory National Service for 20 - year - old males was introduced under the National Service Act (1964). The selection of conscripts was made by a sortition or lottery draw based on date of birth, and conscripts were obligated to give two years' continuous full - time service, followed by a further three years on the active reserve list. The full - time service requirement was reduced to eighteen months in October 1971.
  Fact 2.0: In 1964 compulsory National Service for 20-year-old males was introduced under the National Service Act (1964).
  Fact 2.1: Conscripts were selected by a sortition or lottery draw based on date of birth.
  Fact 2.2: Conscripts were obligated to give two years' continuous full-time service.
  Fact 2.3: Conscripts were obligated to serve a further three years on the active reserve list after full-time service.
  Fact 2.4: The full-time service requirement was reduced to eighteen months in October 1971.

Retrieved items:
<item 1>
Military history of the United States
World War II holds a special place in the American psyche as the country's greatest triumph, and the U.S. military personnel of World War II are frequently
referred to as "the Greatest Generation." Over 16 million served (about 11% of the population), and over 400,000 died during the war. The U.S. emerged as one of
the two undisputed superpowers along with the Soviet Union, and unlike the Soviet Union, the U.S. homeland was virtually untouched by the ravages of war. During
and following World War II, the United States and Britain developed an increasingly strong defense and intelligence relationship. Manifestations of this include
extensive basing of U.S. forces in the UK, shared intelligence, shared military technology (e.g. nuclear technology), and shared procurement.
</item 1>

<item 2>
Declaration of war by the United States
The last time the United States declared war on any nation was in 1942, when war was declared against Axis - allied Hungary, Bulgaria, and Romania, because
President Franklin Roosevelt thought it was improper to engage in hostilities against a country without a declaration of war. Since then, every American
president has used military force without a declaration of war.
</item 2>

<item 3>
Reserve Officers' Training Corps (Philippines)
ROTC in the Philippines began in 1912 when the Philippine Constabulary commenced with military instruction at the University of the Philippines. The
university's Board of Regents then made representations to the United States Department of War through the Governor - General and received the services of a
United States Army officer who took on the duties of a professor of Military Science. Through this arrangement, the first official ROTC unit in the Philippines
was established in the University of the Philippines on 3 July 1922.
</item 3>

<item 4>
Legends of the Fall
Legends of the Fall is a 1994 American epic historical drama film directed by Edward Zwick and starring Brad Pitt, Anthony Hopkins, Aidan Quinn, Julia Ormond
and Henry Thomas. Based on the 1979 novella of the same title by Jim Harrison, the film is about three brothers and their father living in the wilderness and
plains of Montana in the early 20th century and how their lives are affected by nature, history, war and love. The film's time frame spans from World War I
through the Prohibition era, ending with a brief scene set in 1963. The film was nominated for three Academy Awards and won for Best Cinematography (John Toll).
Both the film and book contain occasional Cornish language terms, the Ludlows being a Cornish emigrant family.
</item 4>

<item 5>
John Kerry
During the night of December 2 and early morning of December 3, 1968, Kerry was in charge of a small boat operating near a peninsula north of Cam Ranh Bay
together with a Swift boat (PCF-60). According to Kerry and the two crewmen who accompanied him that night, Patrick Runyon and William Zaladonis, they surprised
a group of Vietnamese men unloading sampans at a river crossing, who began running and failed to obey an order to stop. As the men fled, Kerry and his crew
opened fire on the sampans and destroyed them, then rapidly left. During this encounter, Kerry received a shrapnel wound in the left arm above the elbow. It was
for this injury that Kerry received his first Purple Heart Medal.
</item 5>

<item 6>
The Birth of a Nation (2016 film)
In November 2014, development was underway, and Armie Hammer joined the cast. By April 2015, Aja Naomi King and Gabrielle Union joined the cast. In subsequent
months, Penelope Ann Miller, Jackie Earle Haley, and Mark Boone Junior also joined. Filming took place in Georgia in May 2015 and lasted 27 days. Parker used
the a cappella choir from Wiley College on the soundtrack. Parker had previously been part of a cast that portrayed historical figures from Wiley, in The Great
Debaters.
</item 6>

<item 7>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 7>

<item 8>
Military history of the United States
The Persian Gulf War was a conflict between Iraq and a coalition force of 34 nations led by the United States. The lead up to the war began with the Iraqi
invasion of Kuwait in August 1990 which was met with immediate economic sanctions by the United Nations against Iraq. The coalition commenced hostilities in
January 1991, resulting in a decisive victory for the U.S. led coalition forces, which drove Iraqi forces out of Kuwait with minimal coalition deaths. Despite
the low death toll, over 180,000 US veterans would later be classified as "permanently disabled" according to the US Department of Veterans Affairs (see Gulf
War Syndrome). The main battles were aerial and ground combat within Iraq, Kuwait and bordering areas of Saudi Arabia. Land combat did not expand outside of the
immediate Iraq/Kuwait/Saudi border region, although the coalition bombed cities and strategic targets across Iraq, and Iraq fired missiles on Israeli and Saudi
cities.
</item 8>

<item 9>
The Proud and Profane
The Proud and Profane is a 1956 dramatic war romance made by William Perlberg-George Seaton Productions for Paramount Pictures. It was directed by George Seaton
and produced by William Perlberg, from a screenplay by George Seaton, based on the 1953 novel "The Magnificent Bastards" by Lucy Herndon Crockett. The film
stars William Holden and Deborah Kerr with Thelma Ritter, Dewey Martin, William Redfield and Peter Hansen in supporting roles.
</item 9>

<item 10>
United States declaration of war on Germany (1917)
On April 2, 1917, President Woodrow Wilson asked a special joint session of the United States Congress for a declaration of war against the German Empire.
Congress responded with the declaration on April 6.
</item 10>

<item 11>
Saving Private Ryan
An elderly veteran visits the Normandy American Cemetery and Memorial with his family. Upon seeing one particular grave, he falls to his knees overcome with
emotion. The scene then shifts to the morning of June 6, 1944, as American soldiers land on Omaha Beach as part of the Normandy Invasion. They suffer heavy
losses in assaulting German defensive positions of artillery and machine guns raining down intense fire on the American forces. Captain John H. Miller of the
2nd Ranger Battalion assembles a group to penetrate the German defenses, leading to a breakout from the beach. Elsewhere on the beach, a dead soldier lies face
- down in the bloody surf; his pack is stenciled Ryan, S.
</item 11>

<item 12>
Declaration of war by the United States
The United States has formally declared war against foreign nations five separate times, each upon prior request by the President of the United States. Four of
those five declarations came after hostilities had begun. James Madison reported that in the Federal Convention of 1787, the phrase ``make war ''was changed
to`` declare war'' in order to leave to the Executive the power to repel sudden attacks but not to commence war without the explicit approval of Congress.
Debate continues as to the legal extent of the President's authority in this regard. Public opposition to American involvement in foreign wars, particularly
during the 1930s, was expressed as support for a Constitutional Amendment that would require a national referendum on a declaration of war. Several
Constitutional Amendments, such as the Ludlow Amendment, have been proposed that would require a national referendum on a declaration of war.
</item 12>

<item 13>
Thomas Plunkett
Thomas Plunkett (1841 - March 10, 1885) was a color bearer during the American Civil War. He carried the banner of the 21st Regiment Massachusetts Volunteer
Infantry at the Battle of Fredericksburg when a cannon blast took away both of his arms and wounded him in the chest. He pressed the flag against his chest with
what remained of his arms and continued until one of the color guard took the flag from him so he could retire. Both of his arms were eventually amputated, and
it would take another two years for him to recover. For his actions during the battle Plunkett received the Medal of Honor. Battery Plunkett, a battery of two
4-inch rapid firing guns at Fort Warren on Georges Island in Boston Harbor (MA), was completed in 1899 and named in his honor.
</item 13>

<item 14>
Korean War
On 23 September 1946, an 8,000-strong railroad worker strike began in Pusan. Civil disorder spread throughout the country in what became known as the Autumn
uprising. On 1 October 1946, Korean police killed three students in the Daegu Uprising; protesters counter-attacked, killing 38 policemen. On 3 October, some
10,000 people attacked the Yeongcheon police station, killing three policemen and injuring some 40 more; elsewhere, some 20 landlords and pro-Japanese South
Korean officials were killed. The USAMGIK declared martial law.
</item 14>

<item 15>
A Farewell to Arms
The novel is divided into five sections. In the first, Frederic Henry, an American paramedic serving in the Italian Army, is introduced to Catherine Barkley, an
English nurse, by his good friend and roommate, Rinaldi, a surgeon. Frederic attempts to seduce her; although he does n't want a serious relationship, his
feelings for Catherine build. Frederic is wounded in the knee by a mortar on the Italian Front and sent to a hospital in Milan, where Catherine is also sent.
</item 15>

<item 16>
Saving Private Ryan
In the present day, an elderly veteran visits the Normandy American Cemetery and Memorial with his family. Upon seeing one particular grave, he falls to his
knees overcome with emotion. The scene then shifts to the morning of June 6, 1944, as American soldiers land on Omaha Beach as part of the Normandy Invasion.
They suffer heavy losses in assaulting German positions defended by artillery and machine guns. Captain John H. Miller of the 2nd Ranger Battalion assembles a
group to penetrate the German defenses, leading to a breakout from the beach. Elsewhere on the beach, a dead soldier is face down in the bloody surf; his pack
is stenciled Ryan, S.
</item 16>

<item 17>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message for the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high security level assigned
to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the U.S.
Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United States,
bringing the United States fully into World War II.
</item 17>

<item 18>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film, adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and the
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner. It follows her romantic pursuit of
Ashley Wilkes, who is married to his cousin, Melanie Hamilton, and her subsequent marriage to Rhett Butler. The leading roles are played by Vivien Leigh
(Scarlett), Clark Gable (Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 18>

<item 19>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner, from her romantic pursuit of Ashley
Wilkes, who is married to his cousin, Melanie Hamilton, to her marriage to Rhett Butler. The leading roles are portrayed by Vivien Leigh (Scarlett), Clark Gable
(Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 19>

<item 20>
States of Grace
States of Grace (also known as God's Army 2: States of Grace) is a 2005 drama film directed by Richard Dutcher and starring Lucas Fleischer, Jeffrey Scott
Kelly, and J. J. Boone. It tells the story of two Mormon missionaries in Santa Monica, California. While it features none of the original main characters from
"God's Army", it is set in the same location and has some of the original secondary characters.
</item 20>

<item 21>
Grievous Bodily Harm
"Grievous Bodily Harm" grossed $82,267 at the box office in Australia. However it did sell to American company Fries Entertainment for over $1 million.
</item 21>

<item 22>
Declaration of war by the United States
For the United States, Article One, Section Eight of the Constitution says ``Congress shall have power to... declare War. ''However, that passage provides no
specific format for what form legislation must have in order to be considered a`` declaration of war'' nor does the Constitution itself use this term. In the
courts, the United States Court of Appeals for the First Circuit, in Doe v. Bush, said: ``(T) he text of the October Resolution itself spells out justifications
for a war and frames itself as an 'authorization' of such a war. ''in effect saying an authorization suffices for declaration and what some may view as a formal
Congressional`` Declaration of War'' was not required by the Constitution.
</item 22>

<item 23>
Declaration of war by the United States
For the United States, Article One, Section Eight of the Constitution says ``Congress shall have power to... declare War ''. However, that passage provides no
specific format for what form legislation must have in order to be considered a`` declaration of war'' nor does the Constitution itself use this term. In the
courts, the United States Court of Appeals for the First Circuit, in Doe v. Bush, said: ``(T) he text of the October Resolution itself spells out justifications
for a war and frames itself as an 'authorization' of such a war. ''in effect saying an authorization suffices for declaration and what some may view as a formal
Congressional`` Declaration of War'' was not required by the Constitution.
</item 23>

<item 24>
Australia in the Korean War
The Liberal government of Australia, led by Prime Minister Robert Menzies, immediately responded to the UN resolution by offering military assistance. 17,000
Australians served in the Korean War between 1950 and 1953, and they suffered 339 dead, and 1200 wounded.
</item 24>

<item 25>
Conscription in Australia
In 1964 compulsory National Service for 20 - year - old males was introduced under the National Service Act (1964). The selection of conscripts was made by a
sortition or lottery draw based on date of birth, and conscripts were obligated to give two years' continuous full - time service, followed by a further three
years on the active reserve list. The full - time service requirement was reduced to eighteen months in October 1971.
</item 25>

<item 26>
The Code of Conduct and the Vietnam Prisoners of War
The Code of Conduct and the Vietnam War is a report from an individual research project conducted by John McCain, Commander, United States Navy, at the National
War College. It has a 44 pages and was released on April 8, 1974.
</item 26>

<item 27>
Born in the U.S.A. (song)
``Born in the U.S.A. ''is a 1984 song written and performed by Bruce Springsteen, and released on the album of the same name. One of Springsteen's best - known
singles, Rolling Stone ranked the song 275th on their list of`` The 500 Greatest Songs of All Time'', and in 2001, the RIAA's Songs of the Century placed the
song 59th (out of 365). The song addresses the harmful effects of the Vietnam War on Americans and the treatment of Vietnam veterans upon their return home. It
is an ironic retort to the indifference and hostility with which Vietnam veterans were met.
</item 27>

<item 28>
Military history of the United States during World War II
Following the attack on Pearl Harbor, President Roosevelt officially pronounced 7 December 1941, as ``a date which will live in infamy ''and asked for a
declaration of war on Japan before a joint session of Congress on 8 December 1941. The motion passed with only one vote against it, in both chambers. Just three
days later, on 11 December 1941 Adolf Hitler declared war on the United States, and had already remarked on the evening of the date of the Japanese attack
that`` We ca n't lose the war at all. We now have an ally which has never been conquered in 3,000 years''.
</item 28>

<item 29>
United States declaration of war upon Germany (1941)
December 11, 1941, the United States Congress declared war upon Germany (Pub. L. 77 -- 331, Sess. 1, ch. 564, 55 Stat. 796), hours after Germany declared war on
the United States after the Japanese attack on Pearl Harbor. The vote was 88 -- 0 in the Senate and 393 -- 0 in the House.
</item 29>

<item 30>
Legends of the Fall
Legends of the Fall is a 1994 American epic historical drama film directed by Edward Zwick and starring Brad Pitt, Anthony Hopkins, Aidan Quinn, Julia Ormond
and Henry Thomas. Based on the 1979 novella of the same title by Jim Harrison, the film is about three brothers and their father living in the wilderness and
plains of Montana in the early 20th century and how their lives are affected by nature, history, war, and love. The film's time frame spans from World War I
through the Prohibition era, ending with a brief scene set in 1963. The film was nominated for three Academy Awards and won for Best Cinematography (John Toll).
Both the film and book contain occasional Cornish language terms, the Ludlows being a Cornish emigrant family.
</item 30>

<item 31>
Iraq War
The Iraq War was a protracted armed conflict that began in 2003 with the invasion of Iraq by a United States - led coalition that overthrew the government of
Saddam Hussein. The conflict continued for much of the next decade as an insurgency emerged to oppose the occupying forces and the post-invasion Iraqi
government. An estimated 151,000 to 600,000 or more Iraqis were killed in the first 3 -- 4 years of conflict. The U.S. became re-involved in 2014 at the head of
a new coalition; the insurgency and many dimensions of the civil armed conflict continue. The invasion occurred as part of a declared war against international
terrorism and its sponsors under the administration of U.S. President George W. Bush following the September 11 terrorist attacks.
</item 31>

<item 32>
13 Hours: The Secret Soldiers of Benghazi
On January 14, 2015, John Krasinski was cast in the film, to play one of the lead roles, a former US Navy SEAL. On February 3, Pablo Schreiber also signed on to
star in the film, playing Kris "Tanto" Paronto, one of the six-man security team. On February 6, James Badge Dale was set to star, as the leader of the security
team. Max Martini was cast as another member of the security team on February 17, 2015. David Denman signed on to star in the film on March 3, 2015, playing
Boon, an elite sniper. On March 5, 2015, THR reported that Dominic Fumusa also signed on, to play John "Tig" Tiegen, one of the members of the security team,
who is also a former Marine with weapons expertise. Freddie Stroma was added to the cast on March 17, 2015 to play the role of an undercover CIA officer in
Libya. On May 7, 2015, Toby Stephens was set to play Glen "Bub" Doherty, another of the security team members.
</item 32>

<item 33>
Death Mills
Death Mills (or Die Todesmühlen) is a 1945 American film directed by Billy Wilder and produced by the United States Department of War. The film was intended for
German audiences to educate them about the atrocities committed by the Nazi regime. For the German version, "Die Todesmühlen", Hanus Burger is credited as the
writer and director, while Wilder supervised the editing. Wilder is credited with directing the English-language version.
</item 33>

<item 34>
Article One of the United States Constitution
Congress has several powers related to war and the armed forces. Under the War Powers Clause, only Congress may declare war, but in several cases it has,
without declaring war, granted the President the authority to engage in military conflicts. Five wars have been declared in United States' history: the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I and World War II. Some historians argue that the legal doctrines and legislation
passed during the operations against Pancho Villa constitute a sixth declaration of war. Congress may grant letters of marque and reprisal. Congress may
establish and support the armed forces, but no appropriation made for the support of the army may be used for more than two years. This provision was inserted
because the Framers feared the establishment of a standing army, beyond civilian control, during peacetime. Congress may regulate or call forth the state
militias, but the states retain the authority to appoint officers and train personnel. Congress also has exclusive power to make rules and regulations governing
the land and naval forces. Although the executive branch and the Pentagon have asserted an ever - increasing measure of involvement in this process, the U.S.
</item 34>

<item 35>
Affirmative action in the United States
On July 26, Truman mandated the end of hiring and employment discrimination in the federal government, reaffirming FDR's order of 1941.:40 He issued two
executive orders on July 26, 1948: Executive Order 9980 and Executive Order 9981. Executive Order 9980, named Regulations Governing for Employment Practices
within the Federal Establishment, instituted fair employment practices in the civilian agencies of the federal government. The order created the position of
Fair Employment Officer. The order "established in the Civil Service Commission a Fair Employment Board of not less than seven persons." Executive Order 9981,
named Establishing the President's Committee on Equality of Treatment and Opportunity in the Armed Services, called for the integration of the Armed Forces and
the creation of the National Military Establishment to carry out the executive order.
</item 35>

<item 36>
Canadian Armed Forces
At the end of the Second World War, Canada possessed the fourth-largest air force and fifth-largest naval surface fleet in the world, as well as the largest
volunteer army ever fielded. Conscription for overseas service was introduced only near the end of the war, and only 2,400 conscripts actually made it into
battle. Originally, Canada was thought to have had the third-largest navy in the world, but with the fall of the Soviet Union, new data based on Japanese and
Soviet sources found that to be incorrect.
</item 36>

<item 37>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 37>

<item 38>
Guilty of Treason
Guilty of Treason is a 1950 American drama film directed by Felix E. Feist and starring Charles Bickford, Bonita Granville and Paul Kelly. Also known by the
alternative title Treason, it is an anti-communist and anti-Soviet film about the story of József Mindszenty, a Roman Catholic cardinal from Hungary. Mindszenty
spoke out against the Nazi occupation of his country during World War II, as well as the later Communist regime. Because of his opposition to the Soviet regime,
Mindszenty was arrested and tortured. After his release, he took refuge in the US Embassy in Budapest for many years, maintaining his support for the Hungarians
who wanted an end to the Russian occupation.
</item 38>

<item 39>
The Things They Carried
The Things They Carried (1990) is a collection of linked short stories by American novelist Tim O'Brien, about a platoon of American soldiers fighting on the
ground in the Vietnam War. His third book about the war, it is based upon his experiences as a soldier in the 23rd Infantry Division.
</item 39>

<item 40>
Military history of the United States during World War II
The military history of the United States in World War II covers the war against Germany, Italy, Japan and starting with the 7 December 1941 attack on Pearl
Harbor. During the first two years of World War II, the United States had maintained formal neutrality as made officially in the Quarantine Speech delivered by
U.S. President Franklin D. Roosevelt in 1937, while supplying Britain, the Soviet Union, and China with war material through the Lend - Lease Act which was
signed into law on 11 March 1941, as well as deploying the U.S. military to replace the British invasion forces in Iceland. In the Pacific Theater, there was
unofficial early U.S. combat activity such as the Flying Tigers. The U.S. economic sanctions on Japan, as part of the effort to deter Japanese military
aggression in Asia and the Pacific, was a major cause of the Japanese attack on Pearl Harbor.
</item 40>

<item 41>
21 Days
With Vivien Leigh's star turn due to her performance as Scarlett O'Hara in "Gone with the Wind" (1939), Korda shelved "21 Days" for two years before releasing
it to Columbia Pictures. Bosley Crowther in his review for "The New York Times", said, "True, it is no deathless drama—is little more than a cultivated
penny-thriller, in fact—and Miss Leigh, as the party of the second part, is required to devote her charm and talents to nothing more constructive than making
the apparently inevitable parting from poor Mr. Olivier seem exceedingly painful, indeed. But it is a highly charged "meller," rigid throughout with suspense
and nicely laced with much tender emotion."
</item 41>

<item 42>
United States Army
The United States joined World War II in December 1941 after the Japanese attack on Pearl Harbor. On the European front, U.S. Army troops formed a significant
portion of the forces that captured North Africa and Sicily, and later fought in Italy. On D-Day, June 6, 1944, and in the subsequent liberation of Europe and
defeat of Nazi Germany, millions of U.S. Army troops played a central role. In the Pacific War, U.S. Army soldiers participated alongside the United States
Marine Corps in capturing the Pacific Islands from Japanese control. Following the Axis surrenders in May (Germany) and August (Japan) of 1945, army troops were
deployed to Japan and Germany to occupy the two defeated nations. Two years after World War II, the Army Air Forces separated from the army to become the United
States Air Force in September 1947 after decades of attempting to separate. Also, in 1948, the army was desegregated by order of President Harry S. Truman.
</item 42>

<item 43>
Korean War
In contrast, the ROK Army defenders were relatively unprepared and ill-equipped. In South to the Naktong, North to the Yalu (1961), R.E. Appleman reports the
ROK forces' low combat readiness as of 25 June 1950. The ROK Army had 98,000 soldiers (65,000 combat, 33,000 support), no tanks (they had been requested from
the U.S. military, but requests were denied), and a 22-piece air force comprising 12 liaison-type and 10 AT6 advanced-trainer airplanes. There were no large
foreign military garrisons in Korea at the time of the invasion, but there were large U.S. garrisons and air forces in Japan.
</item 43>

<item 44>
Gone with the Wind (film)
Gone with the Wind Theatrical pre-release poster Directed by Victor Fleming Produced by David O. Selznick Screenplay by Sidney Howard Based on Gone with the
Wind by Margaret Mitchell Starring Clark Gable Vivien Leigh Leslie Howard Olivia de Havilland Music by Max Steiner Cinematography Ernest Haller Edited by Hal C.
Kern James E. Newcom Production companies Selznick International Pictures Metro - Goldwyn - Mayer Distributed by Loew's Inc. Release date December 15, 1939
(1939 - 12 - 15) (Atlanta premiere) Running time 221 minutes 234 -- 238 minutes (with overture, intermission, entr'acte, and exit music) Country United States
Language English Budget $3.85 million Box office > $390 million
</item 44>

<item 45>
Small Soldiers
Small Soldiers is a 1998 American science fiction war film, directed by Joe Dante and starring Kirsten Dunst and Gregory Smith, and the voices of Frank Langella
and Tommy Lee Jones. It revolves around a conflict between two factions of sentient action figures, the Gorgonites and the Commando Elite. When an adolescent
brings the Gorgonites to his home, he and those around him become targeted by the Commando Elite, who are programmed to eliminate the Gorgonites and their
allies. Frank Langella and Tommy Lee Jones who co-star, are the voices of the leaders of the Gorgonites and the Commando Elite, respectively.
</item 45>

<item 46>
John Kerry
During his tour on the guided missile frigate USS Gridley, Kerry requested duty in South Vietnam, listing as his first preference a position as the commander of
a Fast Patrol Craft (PCF), also known as a "Swift boat." These 50-foot (15 m) boats have aluminum hulls and have little or no armor, but are heavily armed and
rely on speed. "I didn't really want to get involved in the war", Kerry said in a book of Vietnam reminiscences published in 1986. "When I signed up for the
swift boats, they had very little to do with the war. They were engaged in coastal patrolling and that's what I thought I was going to be doing." However, his
second choice of billet was on a river patrol boat, or "PBR", which at the time was serving a more dangerous duty on the rivers of Vietnam.
</item 46>

<item 47>
The Handmaid's Tale
The Handmaid's Tale is set in the Republic of Gilead, a theonomic military dictatorship formed within the borders of what was formerly the United States of
America.
</item 47>

<item 48>
Military history of the United States during World War II
On 11 December 1941, Adolf Hitler and Nazi Germany declared war against the United States, the same day that the United States declared war on Germany and
Italy.
</item 48>

<item 49>
Tears of the Sun
Willis produced "Tears of the Sun" through Cheyenne Enterprises, his production company, and took the title from an early sub–title for "Live Free or Die Hard",
the fourth film in the "Die Hard" series. He filmed the sequel on the condition that he could use its sub-title for his SEALs war film. The cast of "Tears of
the Sun" includes actual African refugees living in the United States.
</item 49>

<item 50>
The Machine Gunners
The Machine Gunners is a children's historical novel by Robert Westall, published by Macmillan in 1975. Set in northeastern England shortly after the Battle of
Britain (February 1941), it features children who find a crashed German aircraft with a machine gun and ammunition; they build a fortress and capture and
imprison a German gunner. The author also wrote a play based on the book, and others have adapted it for television and radio. A sequel, "Fathom Five", set two
years later, was published in 1979.
</item 50>
=== END ITEM id=e57b0ee06247b611 ===
