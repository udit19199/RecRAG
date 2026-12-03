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

This file has 4 items.

=== ITEM id=c825690b67be582f ===
Gold sentences and facts:
Sentence 0: The I-35W Mississippi River bridge (officially known as Bridge 9340) was an eight-lane, steel truss arch bridge that carried Interstate 35W across the Saint Anthony Falls of the Mississippi River in Minneapolis, Minnesota, United States. The bridge opened in 1967 and was Minnesota's third busiest, carrying 140,000 vehicles daily. It had a catastrophic failure during the evening rush hour on August 1, 2007, killing 13 people and injuring 145. The NTSB cited a design flaw as the likely cause of the collapse, noting that a too-thin gusset plate ripped along a line of rivets, and additional weight on the bridge at the time contributed to the catastrophic failure.
  Fact 0.0: The I-35W Mississippi River bridge was officially known as Bridge 9340.
  Fact 0.1: The I-35W Mississippi River bridge was an eight-lane, steel truss arch bridge.
  Fact 0.2: The I-35W bridge carried Interstate 35W across the Saint Anthony Falls of the Mississippi River.
  Fact 0.3: The I-35W bridge is in Minneapolis, Minnesota, United States.
  Fact 0.4: The I-35W bridge opened in 1967.
  Fact 0.5: The I-35W bridge was Minnesota's third busiest bridge.
  Fact 0.6: The I-35W bridge carried 140,000 vehicles daily.
  Fact 0.7: The I-35W bridge had a catastrophic failure during the evening rush hour on August 1, 2007.
  Fact 0.8: The failure killed 13 people.
  Fact 0.9: The failure injured 145 people.
  Fact 0.10: The NTSB cited a design flaw as the likely cause of the collapse.
  Fact 0.11: The NTSB noted that a too-thin gusset plate ripped along a line of rivets.
  Fact 0.12: The NTSB noted that additional weight on the bridge at the time contributed to the catastrophic failure.
Sentence 1: Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
  Fact 1.0: Minneapolis is a city in Ottawa County, Kansas, United States.
  Fact 1.1: Minneapolis, Kansas is the county seat of Ottawa County.
  Fact 1.2: As of the 2010 census, the city population of Minneapolis, Kansas was 2,032.
Sentence 2: The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri, and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads Bridge.
  Fact 2.0: The Merchants Bridge is officially the Merchants Memorial Mississippi Rail Bridge.
  Fact 2.1: The Merchants Bridge is a rail bridge.
  Fact 2.2: The Merchants Bridge crosses the Mississippi River between St. Louis, Missouri, and Venice, Illinois.
  Fact 2.3: The Merchants Bridge is owned by the Terminal Railroad Association of St. Louis.
  Fact 2.4: The Merchants Bridge opened in May 1889.
  Fact 2.5: The Merchants Bridge crossed the river north of the Eads Bridge.

Retrieved items:
<item 1>
Aurora Bridge
The Aurora Bridge (officially called the George Washington Memorial Bridge) is a cantilever and truss bridge that carries State Route 99 (Aurora Avenue North)
over the west end of Seattle's Lake Union and connects Queen Anne and Fremont. The bridge is located just east of the Fremont Cut, which itself is spanned by
the Fremont Bridge.
</item 1>

<item 2>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 2>

<item 3>
Blackfriars Railway Bridge
Blackfriars Railway Bridge is a railway bridge crossing the River Thames in London, between Blackfriars Bridge and the Millennium Bridge.
</item 3>

<item 4>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 4>

<item 5>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 5>

<item 6>
John T. Loughran Bridge
The John T. Loughran Bridge carries U.S. Route 9W (US 9W) over Rondout Creek between Kingston and Port Ewen, New York, United States. It also crosses over Ferry
Street on the Kingston side. It is located just downriver from the historic Kingston-Port Ewen Suspension Bridge, which carried 9W until the Loughran Bridge was
constructed. It is just upriver from where the Rondout empties into the Hudson River.
</item 6>

<item 7>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 7>

<item 8>
Delaware Memorial Bridge
The Delaware Memorial Bridge is a twin suspension bridge crossing the Delaware River. The toll bridges carry Interstate 295 and U.S. Route 40 between Delaware
and New Jersey. The bridge was designed by the firm known today as HNTB with consulting help from engineer Othmar Ammann, whose other designs include the Walt
Whitman Bridge (which is similar in appearance, except for the fact that it is a single span) and Verrazzano-Narrows Bridge. It is also one of only two
crossings of the Delaware River with both U.S. Highway and Interstate Highway designations, the other being the Benjamin Franklin Bridge.
</item 8>

<item 9>
Senator Robert D. Fleming Bridge
The Senator Robert D. Fleming Bridge, commonly known as the 62nd Street Bridge, is a truss bridge that carries Pennsylvania Route 8 across the Allegheny River
between the Pittsburgh neighborhoods of Morningside and Lawrenceville and Sharpsburg, Pennsylvania.
</item 9>

<item 10>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 10>

<item 11>
Delaware Route 404
Delaware Route 404 (DE 404) is a major state highway in Sussex County, Delaware that spans the width of the state. DE 404's western terminus is at the Maryland
border northwest of Bridgeville, where it continues as Maryland Route 404 (MD 404), and its eastern terminus is at the Five Points intersection with U.S. Route
9 (US 9), DE 1, and US 9 Business (US 9 Bus.). The route passes through rural areas as well as the towns of Bridgeville and Georgetown. DE 404 runs concurrent
with DE 18 from east of Bridgeville to Georgetown and with US 9 from Georgetown to Five Points. DE 404 has a business route, DE 404 Bus., that passes through
Bridgeville and a truck route, DE 404 Truck, that bypasses Georgetown. DE 404, along with MD 404, serves as a major route connecting the Chesapeake Bay Bridge
and the Baltimore-Washington Metropolitan Area with the Delaware Beaches.
</item 11>

<item 12>
Bridge in Clinton Township
Bridge in Clinton Township is a historic Pratt through truss bridge located in Clinton Township, Venango County, Pennsylvania. It was built by the Smith Bridge
Company of Toledo, Ohio in 1887. It measures and crosses the Scrubgrass Creek.
</item 12>

<item 13>
Francis Scott Key Bridge (Baltimore)
The Francis Scott Key Bridge, also known as the Outer Harbor Bridge or simply the Key Bridge, is a steel arch-shaped continuous through truss bridge spanning
the Patapsco River in Baltimore, Maryland, USA. The main span of is the third longest span of any continuous truss in the world. It is also the longest bridge
in the Baltimore area.
</item 13>

<item 14>
Ledyard Bridge
The Ledyard Bridge crosses the Connecticut River to connect Hanover, New Hampshire to Norwich, Vermont. It is the third bridge at this crossing to bear the name
of the adventurer John Ledyard.
</item 14>

<item 15>
Monongahela City Bridge
The Monongahela City Bridge spans the Monongahela River from the City of Monongahela in Washington County, Pennsylvania to Forward Township in Allegheny County,
Pennsylvania. It was constructed to replace a bridge which was 1/4 of a mile north of its location at First and Main Streets, and it opened to traffic in 1990.
</item 15>

<item 16>
Richmond Bridge, London
Richmond Bridge is an 18th-century stone arch bridge that crosses the River Thames at Richmond, connecting the two halves of the present-day London Borough of
Richmond upon Thames. It was designed by James Paine and Kenton Couse.
</item 16>

<item 17>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 17>

<item 18>
Southampton
The River Test runs along the western border of the city, separating it from the New Forest. There are bridges over the Test from Southampton, including the
road and rail bridges at Redbridge in the south and the M27 motorway to the north. The River Itchen runs through the middle of the city and is bridged in
several places. The northernmost bridge, and the first to be built, is at Mansbridge, where the A27 road crosses the Itchen. The original bridge is closed to
road traffic, but is still standing and open to pedestrians and cyclists. The river is bridged again at Swaythling, where Woodmill Bridge separates the tidal
and non tidal sections of the river. Further south is Cobden Bridge which is notable as it was opened as a free bridge (it was originally named the Cobden Free
Bridge), and was never a toll bridge. Downstream of the Cobden Bridge is the Northam Railway Bridge, then the Northam Road Bridge, which was the first major
pre-stressed concrete bridge to be constructed in the United Kingdom. The southernmost, and newest, bridge on the Itchen is the Itchen Bridge, which is a toll
bridge.
</item 18>

<item 19>
Tappan Zee Bridge (2017–present)
The New Tappan Zee Bridge, also known as the New NY Bridge and officially named the Governor Mario M. Cuomo Bridge after the late former governor Mario Cuomo,
is a twin cable - stayed bridge being built to replace the current original Tappan Zee Bridge over New York's Hudson River. The new bridges are to the north of
and roughly parallel to the existing Tappan Zee Bridge, and cross the Hudson River in a parallel east - to - west direction. In the final configuration, the
north span will carry the northbound traffic of I - 87, westbound traffic of I - 287, and a bicycle / pedestrian path, with the south span that will carry
southbound and eastbound traffic of I - 87 and I - 287, respectively. Construction began in 2013, and at 1: 36 A.M. on August 26, 2017, the north span
officially opened to westbound traffic. Eastbound traffic was switched onto the same span on October 6, 2017.
</item 19>

<item 20>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 20>

<item 21>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 21>

<item 22>
Konrad Adenauer Bridge
The Konrad Adenauer Bridge (in German: Konrad-Adenauer-Brücke) is one of two road bridges crossing the Rhine between the German cities of Mannheim and
Ludwigshafen am Rhein. The other bridge is the Kurt Schumacher Bridge.
</item 22>

<item 23>
Confederation Bridge
The Confederation Bridge (French: Pont de la Confédération) spans the Abegweit Passage of Northumberland Strait. It links Prince Edward Island with mainland New
Brunswick, Canada. Before its official naming, Prince Edward Islanders often referred to the bridge as the ``Fixed Link ''. Construction took place from October
1993 to May 1997 and cost C $1.3 billion. The 12.9 - kilometre (8 mi) bridge opened on May 31, 1997.
</item 23>

<item 24>
Cumberland River
Although the Cumberland River basin is predominantly rural, there are also some large cities on the river, including Nashville and Clarksville, both in
Tennessee. In addition, the river system has been extensively developed for flood control, with major dams impounding both the main stem and many of its
important tributaries.
</item 24>

<item 25>
Province of Maryland
The Province of Maryland was an English and later British colony in North America that existed from 1632 until 1776, when it joined the other twelve of the
Thirteen Colonies in rebellion against Great Britain and became the U.S. state of Maryland. Its first settlement and capital was St. Mary's City, in the
southern end of St. Mary's County, which is a peninsula in the Chesapeake Bay and is also bordered by four tidal rivers.
</item 25>

<item 26>
West Hickory Bridge
The West Hickory Bridge is a girder bridge that carries Pennsylvania Route 127 across the Allegheny River in rural Forest County, Pennsylvania. Spanning the
river between Harmony Township and Hickory Township, it is named for the village of West Hickory.
</item 26>

<item 27>
Marquette–Joliet Bridge
The Marquette–Joliet Bridge is a bridge crossing the Mississippi River, connecting Marquette, Iowa and Prairie du Chien, Wisconsin. Local residents refer to the
bridge as the Prairie Bridge or the Marquette Bridge; both terms are used equally.
</item 27>

<item 28>
New York City
New York City is located on one of the world's largest natural harbors, and the boroughs of Manhattan and Staten Island are (primarily) coterminous with islands
of the same names, while Queens and Brooklyn are located at the west end of the larger Long Island, and The Bronx is located at the southern tip of New York
State's mainland. This situation of boroughs separated by water led to the development of an extensive infrastructure of bridges and tunnels. Nearly all of the
city's major bridges and tunnels are notable, and several have broken or set records.
</item 28>

<item 29>
Willimansett Bridge
The Willimansett Bridge is a steel truss bridge over the Connecticut River located between Chicopee, Massachusetts and Holyoke, Massachusetts. It carries
Massachusetts state routes 116 and 141.
</item 29>

<item 30>
Somerset
The people of Somerset are mentioned in the Anglo-Saxon Chronicle's entry for AD 845, in the inflected form "Sumursætum", and the county is recorded in the
entry for 1015 using the same name. The archaic name Somersetshire was mentioned in the Chronicle's entry for 878. Although "Somersetshire" was in common use as
an alternative name for the county, it went out of fashion in the late 19th century, and is no longer used possibly due to the adoption of "Somerset" as the
county's official name after the establishment of the county council in 1889. As with other counties not ending in "shire," the suffix was superfluous, as there
was no need to differentiate between the county and a town within it.
</item 30>

<item 31>
Lancaster Crossing
Lancaster Crossing, also known as Indian Ford, Pecos Crossing, Solomon's Ford, Crossing of the Pecos, Crossing Rio Pecos, Ferry of the Pecos, and Ford Canyon
Crossing, is an historic ford and ferry on the Pecos River, between Crockett County and Pecos County just southeast of Sheffield, Texas. Named after nearby Fort
Lancaster, it is one of the few natural fords on the Pecos River, otherwise known for its steep banks that made crossing difficult.
</item 31>

<item 32>
Southampton
The status of the town was changed by a later charter of Charles I by at once the formal separation from Portsmouth and the recognition of Southampton as a
county, In the charter dated 27 June 1640 the formal title of the town became 'The Town and County of the Town of Southampton'. These charters and Royal Grants,
of which there were many, also set out the governance and regulation of the town and port which remained the 'constitution' of the town until the local
government organisation of the later Victorian period which from about 1888 saw the setting up of County Councils across England and Wales and including
Hampshire County Council who now took on some of the function of Government in Southampton Town. In this regime, The Town and County of the Town of Southampton
also became a county borough with shared responsibility for aspects of local government. On 24 February 1964 the status changed again by a Charter of Elizabeth
II, creating the City and County of the City of Southampton.
</item 32>

<item 33>
List of crossings of the Kiskiminetas River
This is a complete list of bridges and dams that span the Kiskiminetas River from its confluence at the Conemaugh River and Loyalhanna Creek to its mouth at the
Allegheny River.
</item 33>

<item 34>
West Branch Run
West Branch Run (also known as West Branch Little Fishing Creek ) is a tributary of Little Fishing Creek in Lycoming County and Columbia County, in
Pennsylvania, in the United States. It is approximately long and flows through Jordan Township, Lycoming County and . The area of the stream's watershed is .
The stream's only named tributary is Shingle Run. West Branch Run flows through a valley known as California Hollow, which is listed as a "locally significant
site" on the Columbia County Natural Areas Inventory. The Shoemaker Covered Bridge also crosses the stream, as does at least one other bridge in Lycoming
County.
</item 34>

<item 35>
Sydney Harbour Bridge
Sydney Harbour Bridge Coordinates 33 ° 51 ′ 08 ''S 151 ° 12 ′ 38'' E ﻿ / ﻿ 33.85222 ° S 151.21056 ° E ﻿ / - 33.85222; 151.21056 Coordinates: 33 ° 51 ′ 08 ''S
151 ° 12 ′ 38'' E ﻿ / ﻿ 33.85222 ° S 151.21056 ° E ﻿ / - 33.85222; 151.21056 Carries Bradfield Highway North Shore railway line 1 pedestrian way 1 cycleway
Crosses Port Jackson (Sydney Harbour) Locale Sydney, Australia (Map) Official name Sydney Harbour Bridge Owner Government of New South Wales Maintained by Roads
and Maritime Services Heritage status Historic listed place Australian Heritage Database 105888 Preceded by Gladesville Bridge Characteristics Design Through
arch bridge Total length 1,149 m (3,770 ft) Width 48.8 m (160 ft) Height 134 m (440 ft) Longest span 503 m (1,650 ft) No. of spans Clearance below 49 m (161 ft)
at mid-span No.
</item 35>

<item 36>
San Luis Bridge
The San Luis Bridge, also known as State Bridge or Bridge over Culebra Creek, is a historic open spandrel arch bridge that crosses Culebra Creek in San Luis,
Colorado. It was built in 1911 as a road bridge, but now serves pedestrian traffic. It is listed on the National Register of Historic Places.
</item 36>

<item 37>
Hartford Bridge, Cheshire
The Hartford Bridge, or Blue Bridge, is a single-span road bridge crossing the River Weaver at Hartford, Cheshire in England. The bridge is located on the A556
as part of the Northwich bypass.
</item 37>

<item 38>
Royal Albert Bridge
The Royal Albert Bridge was designed by Isambard Kingdom Brunel. Surveying started in 1848 and construction commenced in 1854. The first main span was
positioned in 1857 and the completed bridge was opened by Prince Albert on 2 May 1859. Brunel died later that year and his name was then placed above the
portals at either end of the bridge as a memorial. Work was carried out during the twentieth century to replace the approach spans and strengthen the main
spans. It has attracted sightseers since its construction and has appeared in many paintings, photographs, guidebooks, postage stamps and on the UK £2 coin.
Anniversary celebrations took place in 1959 and 2009.
</item 38>

<item 39>
Calvin Coolidge Bridge
The Calvin Coolidge Memorial Bridge is a major crossing of the Connecticut River in western Massachusetts, connecting the towns of Northampton and Hadley. The
bridge carries Route 9 across the river, where it connects to Interstate 91. The bridge is a major bottleneck in Hampshire County—the only major hospital in the
county, Cooley-Dickinson, is located in Northampton on the western side of the bridge. The road approaching the bridge is known as Bridge St. in Northampton
(eastbound) and Russell St. in Hadley (westbound).
</item 39>

<item 40>
Carroll Lee Cropper Bridge
The Carroll Lee Cropper Bridge is a continuous steel arch-shaped truss bridge over the Ohio River between Indiana and Kentucky. Built in 1977, the four-lane
arched truss span provides a western Ohio River crossing for the Interstate 275 beltway around the Cincinnati area. The section of Interstate 275 on the Cropper
bridge is the only Interstate highway in the Cincinnati, Ohio area that goes between Indiana and Kentucky. The bridge is the only highway bridge crossing for
west of the Cincinnati downtown area. The Markland Locks and Dam, which carries Indiana State Road 101 and Kentucky Route 1039, is south and west of the Cropper
Bridge.
</item 40>

<item 41>
Dartford Crossing
The Dartford-Thurrock River Crossing, commonly known as the Dartford Crossing and until 1991 the Dartford Tunnel, is a major road crossing of the River Thames
in England, carrying the A282 road between Dartford in Kent in the south and Thurrock in Essex in the north. It consists of two bored tunnels and the
cable-stayed Queen Elizabeth II Bridge. The only fixed road crossing of the Thames east of Greater London, it is the busiest estuarial crossing in the United
Kingdom, with an average daily use of over 130,000 vehicles. It opened in stages: the west tunnel in 1963, the east tunnel in 1980 and the bridge in 1991. The
crossing, although not officially designated a motorway, is considered part of the M25 motorway's route, using the tunnels northbound and bridge southbound.
Described as one of the most important road crossings in Britain, it suffers from heavy traffic and congestion.
</item 41>

<item 42>
Minneapolis BNSF Rail Bridge
Minneapolis BNSF Rail Bridge is a combination plate girder bridge and truss bridge that spans the main channel of the Mississippi River between downtown
Minneapolis, Minnesota and Nicollet Island in Minneapolis. It is located adjacent to the current Federal Reserve Bank of Minneapolis.
</item 42>

<item 43>
Sauk Rapids Regional Bridge
The Sauk Rapids Regional Bridge is a bridge spanning the Mississippi River in the U. S. city of Sauk Rapids, Minnesota. Construction began on September 26,
2005; the bridge was completed in September 2007 and opened to traffic on October 23, 2007. The official dedication and ribbon-cutting ceremony took place on
November 16, 2007. The bridge replaced the former Sauk Rapids Bridge, located a short distance downriver, which was demolished in the fall and winter of
2007-2008.
</item 43>

<item 44>
Petroleum Street Bridge
The Petroleum Street Bridge is a girder bridge connecting the North Side and South Side neighborhoods of Oil City, Pennsylvania and crosses the Allegheny River.
The bridge sits just downstream from the confluence of Oil Creek and the Allegheny River. The 1995 structure carries two lanes of U.S. Route 62 and was built
during a decade of major refurbishments of Upper Allegheny crossings. Previously, a 1910 truss bridge stood on the site; this structure replaced an earlier
wooden bridge.
</item 44>

<item 45>
Bridge of the Gods (land bridge)
The Bridge of the Gods was a natural dam created by the Bonneville Slide, a major landslide that dammed the Columbia River near present-day Cascade Locks,
Oregon in the Pacific Northwest of the United States. The river eventually breached the bridge and washed much of it away, but the event is remembered in local
legends of the Native Americans as the "Bridge of the Gods".
</item 45>

<item 46>
Bulkeley Bridge
The Bulkeley Bridge (also known as Hartford Bridge, Bridge No. 980A) is the oldest of three highway bridges over the Connecticut River in Hartford, Connecticut.
A stone arch bridge composed of nine spans, the bridge carries Interstate 84, U.S. Route 6, and U.S. Route 44 across the river, connecting Hartford to East
Hartford. As of 2005 the bridge carried an average daily traffic of 142,500 cars. The arches are mounted on stone piers, and vary in length from to ; the total
length of the bridge is .
</item 46>

<item 47>
General William C. Westmoreland Bridge
The General William C. Westmoreland Bridge connects the city of North Charleston with the West Ashley area of Charleston in South Carolina. Composed of twin
spans, it carries two lanes of Interstate 526 in each direction across the Ashley River and the surrounding marshes. It is often referred to as simply the
"Westmoreland Bridge".
</item 47>

<item 48>
Hochdonn High Bridge
The Hochdonn High Bridge ("Hochbrücke Hochdonn" in German) is a railway bridge in the Marsh Railway crossing the Kiel Canal near Hochdonn, Germany. It is a
riveted steel bridge, "exposed to extreme railway traffic".
</item 48>

<item 49>
Cincinnati Southern Bridge
The Cincinnati Southern Bridge, officially the Cincinnati Southern Railroad Swinging Truss Bridge, is a swing bridge that carries the Norfolk Southern Railway
over the Ohio River between Cincinnati, Ohio and Ludlow, Kentucky in the United States. The bridge is composed of four through truss spans: a main span on the
northern side of the bridge, a currently unused swing span on the southern side, and two additional spans over the main shipping channels in the center of the
bridge. The bridge crosses the Ohio River just downstream from downtown Cincinnati, and can be seen clearly from the lower level of the nearby Brent Spence
Bridge.
</item 49>

<item 50>
Jennings Randolph Bridge
The Jennings Randolph Bridge, built in 1977, is the largest Pratt truss bridge in North America. It spans over the Ohio River between Chester, West Virginia and
East Liverpool, Ohio. The bridge is located on U.S. Route 30 and is named after U.S. Senator Jennings Randolph (D-WV). It replaced the 1897 Chester Bridge.
</item 50>
=== END ITEM id=c825690b67be582f ===

=== ITEM id=642568b1b1c84887 ===
Gold sentences and facts:
Sentence 0: Queen Elizabeth II became the longest - reigning British monarch on 9 September 2015 when she surpassed the reign of her great - great - grandmother Victoria. On 6 February 2017 she became the first British monarch to celebrate a sapphire jubilee, commemorating 65 years on the throne.
  Fact 0.0: Queen Elizabeth II became the longest-reigning British monarch on 9 September 2015.
  Fact 0.1: Queen Elizabeth II surpassed the reign of her great-great-grandmother Victoria on 9 September 2015.
  Fact 0.2: Victoria was Queen Elizabeth II's great-great-grandmother.
  Fact 0.3: On 6 February 2017, Queen Elizabeth II became the first British monarch to celebrate a sapphire jubilee.
  Fact 0.4: The sapphire jubilee commemorates 65 years on the throne.
Sentence 1: The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh on 20 November 1947 in Westminster Abbey. Given the rationing of clothing at the time, she still had to purchase the material using ration coupons. The dress was designed by Norman Hartnell. Hartnell's signature was said to be embroidery, and he enjoyed "working with soft, floating fabrics, particularly tulle and chiffon, and with plain, lustrous silks". The dress was made of soft Damascus Prokar, with a high neckline, tailored bodice and a short train.
  Fact 1.0: The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh.
  Fact 1.1: The wedding took place on 20 November 1947 in Westminster Abbey.
  Fact 1.2: Given the rationing of clothing at the time, Princess Elizabeth still had to purchase the material using ration coupons.
  Fact 1.3: The wedding dress was designed by Norman Hartnell.
  Fact 1.4: Hartnell's signature was said to be embroidery.
  Fact 1.5: Hartnell enjoyed working with soft, floating fabrics, particularly tulle and chiffon, and with plain, lustrous silks.
  Fact 1.6: The wedding dress was made of soft Damascus Prokar.
  Fact 1.7: The wedding dress had a high neckline, a tailored bodice and a short train.

Retrieved items:
<item 1>
Queen Victoria
Her reign of 63 years and seven months was longer than that of any of her predecessors and is known as the Victorian era. It was a period of industrial,
cultural, political, scientific, and military change within the United Kingdom, and was marked by a great expansion of the British Empire. She was the last
British monarch of the House of Hanover. Her son and successor, Edward VII, initiated the House of Saxe-Coburg and Gotha, the line of his father.
</item 1>

<item 2>
Elizabeth II
Elizabeth II (Elizabeth Alexandra Mary; born 21 April 1926) has been Queen of the United Kingdom, Canada, Australia, and New Zealand since 6 February 1952.
Additionally, she is Head of the Commonwealth and Queen of 12 countries that have become independent since her accession: Jamaica, Barbados, the Bahamas,
Grenada, Papua New Guinea, Solomon Islands, Tuvalu, Saint Lucia, Saint Vincent and the Grenadines, Belize, Antigua and Barbuda, and Saint Kitts and Nevis.
</item 2>

<item 3>
Buckingham Palace
Widowed in 1861, the grief-stricken Queen withdrew from public life and left Buckingham Palace to live at Windsor Castle, Balmoral Castle and Osborne House. For
many years the palace was seldom used, even neglected. In 1864, a note was found pinned to the fence of Buckingham Palace, saying: "These commanding premises to
be let or sold, in consequence of the late occupant's declining business." Eventually, public opinion forced the Queen to return to London, though even then she
preferred to live elsewhere whenever possible. Court functions were still held at Windsor Castle, presided over by the sombre Queen habitually dressed in
mourning black, while Buckingham Palace remained shuttered for most of the year.
</item 3>

<item 4>
George VI
Albert assumed the regnal name "George VI" to emphasise continuity with his father and restore confidence in the monarchy. The beginning of George VI's reign
was taken up by questions surrounding his predecessor and brother, whose titles, style and position were uncertain. He had been introduced as "His Royal
Highness Prince Edward" for the abdication broadcast, but George VI felt that by abdicating and renouncing the succession Edward had lost the right to bear
royal titles, including "Royal Highness". In settling the issue, George's first act as king was to confer upon his brother the title and style "His Royal
Highness The Duke of Windsor", but the Letters Patent creating the dukedom prevented any wife or children from bearing royal styles. George VI was also forced
to buy from Edward the royal residences of Balmoral Castle and Sandringham House, as these were private properties and did not pass to George VI automatically.
Three days after his accession, on his 41st birthday, he invested his wife, the new queen consort, with the Order of the Garter.
</item 4>

<item 5>
List of British monarchy records
The longest - lived British monarch and ruler is Queen Elizabeth II, the current monarch, who is aged 7004334780000000000 ♠ 91 years, 240 days.
</item 5>

<item 6>
Buckingham Palace
Buckingham Palace (UK: / ˈbʌkɪŋəm ˈpælɪs /) is the London residence and administrative headquarters of the reigning monarch of the United Kingdom. Located in
the City of Westminster, the palace is often at the centre of state occasions and royal hospitality. It has been a focal point for the British people at times
of national rejoicing and mourning.
</item 6>

<item 7>
Westminster Abbey
Since the coronation of William the Conqueror in 1066, all coronations of English and British monarchs have been in Westminster Abbey. There have been at least
16 royal weddings at the abbey since 1100. Two were of reigning monarchs (Henry I and Richard II), although, before 1919, there had been none for some 500
years.
</item 7>

<item 8>
Succession to the British throne
Succession to the British throne is determined by descent, gender (for people born before October 2011), legitimacy, and religion. Under common law, the Crown
is inherited by a sovereign's children or by a childless sovereign's nearest collateral line. The Bill of Rights 1689 and the Act of Settlement 1701, restrict
succession to the throne to the legitimate Protestant descendants of Sophia of Hanover that are in ``communion with the Church of England ''. Spouses of Roman
Catholics were disqualified from 1689 until the law was amended in 2015. Protestant descendants of those excluded for being Roman Catholics are eligible.
</item 8>

<item 9>
List of British monarchy records
The shortest - reigning monarch was Lady Jane Grey who ruled for 9 days from 6 July until 15 July 1553 (although she was only proclaimed queen by the Lords of
the Council on 10 July). Note: Jane's reign is disputed.
</item 9>

<item 10>
Elizabeth II
Elizabeth's many historic visits and meetings include a state visit to the Republic of Ireland and reciprocal visits to and from the Pope. She has seen major
constitutional changes, such as devolution in the United Kingdom, Canadian patriation, and the decolonisation of Africa. She has also reigned through various
wars and conflicts involving many of her realms. She is the world's oldest reigning monarch as well as Britain's longest-lived. In 2015, she surpassed the reign
of her great-great-grandmother, Queen Victoria, to become the longest-reigning British head of state and the longest-reigning queen regnant in world history.
</item 10>

<item 11>
Queen Victoria
Victoria's self-imposed isolation from the public diminished the popularity of the monarchy, and encouraged the growth of the republican movement. She did
undertake her official government duties, yet chose to remain secluded in her royal residences—Windsor Castle, Osborne House, and the private estate in Scotland
that she and Albert had acquired in 1847, Balmoral Castle. In March 1864, a protester stuck a notice on the railings of Buckingham Palace that announced "these
commanding premises to be let or sold in consequence of the late occupant's declining business". Her uncle Leopold wrote to her advising her to appear in
public. She agreed to visit the gardens of the Royal Horticultural Society at Kensington and take a drive through London in an open carriage.
</item 11>

<item 12>
Finances of the British royal family
The British royal family is financed mainly by the hereditary revenues of the Crown. The British Parliament uses a percentage of the Crown Estate, a part of the
Crown's hereditary revenues belonging to the sovereign that is placed at the disposal of the House of Commons, to meet the costs of the sovereign's official
expenditures. This includes the costs of the upkeep of the various royal residences, staffing, travel and state visits, public engagements, and official
entertainment. Other sources of income include revenues from the Duchies of Lancaster and Cornwall, a parliamentary annuity, and income from private
investments. The Keeper of the Privy Purse is Head of the Privy Purse and Treasurer's Office and has overall responsibility for the management of the
sovereign's financial affairs.
</item 12>

<item 13>
Queen Victoria
Through Victoria's reign, the gradual establishment of a modern constitutional monarchy in Britain continued. Reforms of the voting system increased the power
of the House of Commons at the expense of the House of Lords and the monarch. In 1867, Walter Bagehot wrote that the monarch only retained "the right to be
consulted, the right to encourage, and the right to warn". As Victoria's monarchy became more symbolic than political, it placed a strong emphasis on morality
and family values, in contrast to the sexual, financial and personal scandals that had been associated with previous members of the House of Hanover and which
had discredited the monarchy. The concept of the "family monarchy", with which the burgeoning middle classes could identify, was solidified.
</item 13>

<item 14>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 14>

<item 15>
Elizabeth II
When her father died in February 1952, she became Head of the Commonwealth and queen regnant of seven independent Commonwealth countries: the United Kingdom,
Canada, Australia, New Zealand, South Africa, Pakistan, and Ceylon. She has reigned through major constitutional changes, such as devolution in the United
Kingdom, Canadian patriation, and the decolonisation of Africa. Between 1956 and 1992, the number of her realms varied as territories gained independence and
realms, including South Africa, Pakistan, and Ceylon (renamed Sri Lanka), became republics. Her many historic visits and meetings include a state visit to the
Republic of Ireland and visits to or from five popes. Significant events have included her coronation in 1953 and the celebrations of her Silver, Golden, and
Diamond Jubilees in 1977, 2002, and 2012 respectively. In 2017, she became the first British monarch to reach a Sapphire Jubilee. She is the longest - lived and
longest - reigning British monarch as well as the world's longest - reigning queen regnant and female head of state, the oldest and longest - reigning current
monarch and the longest - serving current head of state.
</item 15>

<item 16>
Finances of the British royal family
The British royal family is financed by the hereditary revenues of the Crown. The British Parliament uses a percentage of the Crown Estate, a part of the
Crown's hereditary revenues belonging to the sovereign that is placed at the disposal of the House of Commons, to meet the costs of the sovereign's official
expenditures. This includes the costs of the upkeep of the various royal residences, staffing, travel and state visits, public engagements, and official
entertainment. Other sources of income include revenues from the Duchies of Lancaster and Cornwall, a parliamentary annuity, and income from private
investments. The Keeper of the Privy Purse is Head of the Privy Purse and Treasurer's Office and has overall responsibility for the management of the
sovereign's financial affairs.
</item 16>

<item 17>
List of monarchs in Britain by length of reign
Queen Elizabeth II became the longest - reigning British monarch on 9 September 2015 when she surpassed the reign of her great - great - grandmother Victoria.
On 6 February 2017 she became the first British monarch to celebrate a sapphire jubilee, commemorating 65 years on the throne.
</item 17>

<item 18>
Queen Victoria
Victoria married her first cousin, Prince Albert of Saxe-Coburg and Gotha, in 1840. Their nine children married into royal and noble families across the
continent, tying them together and earning her the sobriquet "the grandmother of Europe". After Albert's death in 1861, Victoria plunged into deep mourning and
avoided public appearances. As a result of her seclusion, republicanism temporarily gained strength, but in the latter half of her reign her popularity
recovered. Her Golden and Diamond Jubilees were times of public celebration.
</item 18>

<item 19>
Buckingham Palace
Buckingham Palace (UK: ) is the London residence and administrative headquarters of the monarch of the United Kingdom. Located in the City of Westminster, the
palace is often at the centre of state occasions and royal hospitality. It has been a focal point for the British people at times of national rejoicing and
mourning.
</item 19>

<item 20>
Westminster Abbey
Since 1066, when Harold Godwinson and William the Conqueror were crowned, the coronations of English and British monarchs have been held there. There have been
at least 16 royal weddings at the abbey since 1100. Two were of reigning monarchs (Henry I and Richard II), although, before 1919, there had been none for some
500 years.
</item 20>
=== END ITEM id=642568b1b1c84887 ===

=== ITEM id=984b8e803f23edda ===
Gold sentences and facts:
Sentence 0: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 0.0: Sony Music Entertainment Inc. is sometimes known as Sony Music or SME.
  Fact 0.1: Sony Music Entertainment Inc. is an American music corporation.
  Fact 0.2: Sony Music Entertainment Inc. is managed and operated by Sony Corporation of America (SCA).
  Fact 0.3: Sony Corporation of America is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 0.4: In 1929, the enterprise was first founded as American Record Corporation (ARC).
  Fact 0.5: In 1938, ARC was renamed Columbia Recording Corporation.
  Fact 0.6: The 1938 renaming followed ARC's acquisition by CBS.
  Fact 0.7: In 1966, the company was reorganized to become CBS Records.
  Fact 0.8: In 1987, Sony Corporation of Japan bought the company.
  Fact 0.9: In 1991, Sony Corporation of Japan renamed the company SME.
  Fact 0.10: Sony Music Entertainment is the world's second largest recorded music company.
  Fact 0.11: Universal Music Group is the world's largest recorded music company.
Sentence 1: Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without any variation.
  Fact 1.0: Four songs were included as bonus tracks to the single release of 'Vilaiyaadu Mankatha'.
  Fact 1.1: All four bonus songs were part of earlier soundtracks by Yuvan Shankar Raja.
  Fact 1.2: All four bonus songs were marketed by Sony Music Entertainment.
  Fact 1.3: 'Dia Dia Dole' was performed by Suchitra for the film 'Avan Ivan'.
  Fact 1.4: 'Goa' is from the same-titled film and features vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy.
  Fact 1.5: 'Yogi Yogi Thaan' is from 'Yogi' and was sung by Blaaze and Neha Bhasin.
  Fact 1.6: The title track from 'Theeradha Vilaiyattu Pillai' was rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith.
  Fact 1.7: The four songs were added in their original composition without any variation.
Sentence 2: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 2.0: The Right Stuff Records is a reissue record label.
  Fact 2.1: The Right Stuff Records was part of EMI.
  Fact 2.2: EMI is now owned by Universal Music Group.
  Fact 2.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 3: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 3.0: Santa Monica was long inhabited by the Tongva people.
  Fact 3.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 3.2: The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà.
  Fact 3.3: Gaspar de Portolà's party camped near the present day intersection of Barrington and Ohio Avenues.
  Fact 3.4: Gaspar de Portolà's party camped there on August 3, 1769.
  Fact 3.5: There are two different versions of the naming of the city.
  Fact 3.6: One version says the city was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 3.7: The feast day of Saint Monica is actually May 4.
  Fact 3.8: Another version says Juan Crespí named the city on account of a pair of springs, the Kuruvungna Springs (Serra Springs).
  Fact 3.9: The Kuruvungna Springs were reminiscent of the tears that Saint Monica shed over her son's early impiety.

Retrieved items:
<item 1>
Vilaiyaadu Mankatha
Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and
were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film
featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the
title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without
any variation.
</item 1>

<item 2>
Tirusulam railway station
Tirusulam railway station is one of the railway stations of the Chennai Beach -- Chengalpattu section of the Chennai Suburban Railway Network. It serves the
neighbourhood of Tirusulam, a suburb of Chennai where the city's airport is located. It is located at a distance of 21 km from Chennai Beach terminus and is
situated on the GST Road across the airport, with an elevation of 20 m above sea level.
</item 2>

<item 3>
Kokkuthoduvai
Kokkuthoduvai or Kokkuththoduvai (pronounced Kokkuth-thodu-vai) is a Town in the Mullaitivu District, Sri Lanka. Some say it translates to
'a-place-where-you-can-touch-the-Egret'. It is located about 30 km South-east of the District capital Mullaitivu. It is a coastal town, located next to Kokkilai
lagoon.
</item 3>

<item 4>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 4>

<item 5>
Asian Man Records
Asian Man Records is a DIY record label run by Mike Park in Monte Sereno, California. Park started a record label and began releasing music in 1989 under the
name Dill Records, with the Asian Man label established May 1996.
</item 5>

<item 6>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 6>

<item 7>
Vijay Eswaran
Vijay Eswaran (born 7 October 1960) is a Malaysian businessman who is the Executive Chairman of the QI Group of Companies, which is headquartered in Hong Kong.
</item 7>

<item 8>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 8>

<item 9>
Ranipet
Ranipet also known as Ranipettai (lit. Queen's colony) is a suburb town and industrial hub of Vellore city in the state of Tamil Nadu in southern India. It is a
medium-sized community located about 20 kilometers from the Vellore city center (from Vellore Fort) and also Ranipet is a part of vellore metropolitan area and
100 kilometers from Chennai, the fourth largest urban area in India. It is a major industrial town located on NH 4 Chennai-Bangalore highway.
</item 9>

<item 10>
Vaikom Padmanabha Pillai
Vaikom Padmanabha Pillai (1767–1809) was a militia leader and military officer of the Kingdom of Travancore (now roughly the Indian state of Kerala). In 1808 he
led an uprising against British control in Travancore. He was captured in 1809 and hanged for his role in the rebellion.
</item 10>
=== END ITEM id=984b8e803f23edda ===

=== ITEM id=ba6d7ab7c0b0745b ===
Gold sentences and facts:
Sentence 0: While not in Oklahoma City proper, other large employers within the MSA region include: Tinker Air Force Base (27,000); University of Oklahoma (11,900); University of Central Oklahoma (2,900); and Norman Regional Hospital (2,800).
  Fact 0.0: Tinker Air Force Base is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 27,000.
  Fact 0.1: The University of Oklahoma is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 11,900.
  Fact 0.2: The University of Central Oklahoma is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 2,900.
  Fact 0.3: Norman Regional Hospital is a large employer within the Oklahoma City MSA region, though not in Oklahoma City proper, with a figure of 2,800.
Sentence 1: The Julian P. Kanter Political Commercial Archive at the University of Oklahoma is a depository for political television and radio commercials. The purpose of the archive is to preserve these materials while making them available for research. The Julian P. Kanter Political Commercial Archive has been designated an official project by Save America's Treasures.
  Fact 1.0: The Julian P. Kanter Political Commercial Archive is at the University of Oklahoma.
  Fact 1.1: The Julian P. Kanter Political Commercial Archive is a depository for political television and radio commercials.
  Fact 1.2: The purpose of the Julian P. Kanter Political Commercial Archive is to preserve these materials while making them available for research.
  Fact 1.3: The Julian P. Kanter Political Commercial Archive has been designated an official project by Save America's Treasures.

Retrieved items:
<item 1>
Oklahoma
Oklahoma (/ ˌoʊkləˈhoʊmə / (listen); Pawnee: Uukuhuúwa, Cayuga: Gahnawiyoˀgeh) is a state in the South Central region of the United States. It is the 20th-most
extensive and the 28th-most populous of the 50 United States. The state's name is derived from the Choctaw words okla and humma, meaning ``red people. ''It is
also known informally by its nickname,`` The Sooner State,'' in reference to the non-Native settlers who staked their claims on land before the official opening
date and the Indian Appropriations Act of 1889, which dramatically increased European - American settlement in the Indian Territory. Oklahoma Territory and
Indian Territory were merged and Indian was dropped from the name. On November 16, 1907, Oklahoma became the 46th state to enter the union. Its residents are
known as Oklahomans, or informally as Okies, and its capital and largest city is Oklahoma City.
</item 1>

<item 2>
Oklahoma City
As of the 2010 census, there were 579,999 people, 230,233 households, and 144,120 families residing in the city. The population density was 956.4 inhabitants
per square mile (321.9/km²). There were 256,930 housing units at an average density of 375.9 per square mile (145.1/km²).
</item 2>

<item 3>
Oklahoma
Oklahoma is host to a diverse range of sectors including aviation, energy, transportation equipment, food processing, electronics, and telecommunications.
Oklahoma is an important producer of natural gas, aircraft, and food. The state ranks third in the nation for production of natural gas, is the 27th-most
agriculturally productive state, and also ranks 5th in production of wheat. Four Fortune 500 companies and six Fortune 1000 companies are headquartered in
Oklahoma, and it has been rated one of the most business-friendly states in the nation, with the 7th-lowest tax burden in 2007.
</item 3>

<item 4>
Commonwealth Elementary School
Commonwealth Elementary School, located in Quezon City, Philippines, is a grade school with the largest student enrolment in the city with approximately 13,000
students in 2007. The school is one of the biggest elementary schools in the country, and is one of the world's most populous grade schools.
</item 4>

<item 5>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 5>

<item 6>
Oklahoma
Oklahoma is part of a geographical region characterized by conservative and Evangelical Christianity known as the "Bible Belt". Spanning the southern and
eastern parts of the United States, the area is known for politically and socially conservative views, even though Oklahoma has more voters registered with the
Democratic Party than with any other party. Tulsa, the state's second largest city, home to Oral Roberts University, is sometimes called the "buckle of the
Bible Belt". According to the Pew Research Center, the majority of Oklahoma's religious adherents – 85 percent – are Christian, accounting for about 80 percent
of the population. The percentage of Oklahomans affiliated with Catholicism is half of the national average, while the percentage affiliated with Evangelical
Protestantism is more than twice the national average – tied with Arkansas for the largest percentage of any state.
</item 6>

<item 7>
Oklahoma City
Oklahoma City is the principal city of the eight-county Oklahoma City Metropolitan Statistical Area in Central Oklahoma and is the state's largest urbanized
area. Based on population rank, the metropolitan area was the 42nd largest in the nation as of 2012.
</item 7>

<item 8>
Julian P. Kanter Political Commercial Archive
The Julian P. Kanter Political Commercial Archive at the University of Oklahoma is a depository for political television and radio commercials. The purpose of
the archive is to preserve these materials while making them available for research. The Julian P. Kanter Political Commercial Archive has been designated an
official project by Save America's Treasures.
</item 8>

<item 9>
Oklahoma City
Oklahoma City is the capital and largest city of the state of Oklahoma. The county seat of Oklahoma County, the city ranks 27th among United States cities in
population. The population grew following the 2010 Census, with the population estimated to have increased to 620,602 as of July 2014. As of 2014, the Oklahoma
City metropolitan area had a population of 1,322,429, and the Oklahoma City-Shawnee Combined Statistical Area had a population of 1,459,758 (Chamber of
Commerce) residents, making it Oklahoma's largest metropolitan area. Oklahoma City's city limits extend into Canadian, Cleveland, and Pottawatomie counties,
though much of those areas outside of the core Oklahoma County area are suburban or rural (watershed). The city ranks as the eighth-largest city in the United
States by land area (including consolidated city-counties; it is the largest city in the United States by land area whose government is not consolidated with
that of a county or borough).
</item 9>

<item 10>
Oklahoma City
While not in Oklahoma City proper, other large employers within the MSA region include: Tinker Air Force Base (27,000); University of Oklahoma (11,900);
University of Central Oklahoma (2,900); and Norman Regional Hospital (2,800).
</item 10>
=== END ITEM id=ba6d7ab7c0b0745b ===
