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

=== ITEM id=893cf2971a1b9c74 ===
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
Briar Creek (Susquehanna River tributary)
Briar Creek is a tributary of the Susquehanna River in Columbia County, Pennsylvania, in the United States. It is in length. The stream has a watershed area of
33.0 square miles. It flows through Briar Creek Township and the borough of Briar Creek. The area near the creek was originally inhabited by the Lenni Lenape
and the Shawanese. European settlers arrived in the 1770s.
</item 1>

<item 2>
Freixo Bridge
The Freixo Bridge () which was inaugurated in 1995 is a Portuguese bridge over the Douro river, connecting Vila Nova de Gaia and Porto. The purpose of its
construction was to create an alternative to Arrábida and D. Luis I bridges. The designers of he bridge are António Reis and Daniel de Sousa. The bridge with
total length of 705 m has 8 spans.
</item 2>

<item 3>
Boston
The Embargo Act of 1807, adopted during the Napoleonic Wars, and the War of 1812 significantly curtailed Boston's harbor activity. Although foreign trade
returned after these hostilities, Boston's merchants had found alternatives for their capital investments in the interim. Manufacturing became an important
component of the city's economy, and by the mid-19th century, the city's industrial manufacturing overtook international trade in economic importance. Until the
early 20th century, Boston remained one of the nation's largest manufacturing centers and was notable for its garment production and leather-goods industries. A
network of small rivers bordering the city and connecting it to the surrounding region facilitated shipment of goods and led to a proliferation of mills and
factories. Later, a dense network of railroads furthered the region's industry and commerce.
</item 3>

<item 4>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 4>

<item 5>
Gaskins Run
Gaskins Run is a tributary of the Susquehanna River in Montour County and Northumberland County, in Pennsylvania, in the United States. It is approximately long
and flows through Liberty Township, Montour County, Mahoning Township, Montour County. The watershed of the stream has an area of . At least one bridge crosses
the stream. It is considered to be both a Coldwater Fishery and a Migratory Fishery.
</item 5>

<item 6>
Ducharme Bridge
The Ducharme Bridge (French: "Pont Ducharme") is a covered bridge with a lattice truss structure, which crosses the Bostonnais River in the center of La
Bostonnais, Quebec. The bridge was built in 1946 and it is long. It was classified as a historic monument in 2006, because it was a late example of an
elaborated town bridge, a truss developed by the Departement of colonization of Quebec at the turn of the 20th century. It was named after Romulus Ducharme, MLA
of Laviolette in 1936-1939 and 1944-1966.
</item 6>

<item 7>
Mercia
When Æthelflæd died in 918, Ælfwynn, her daughter by Æthelred, succeeded as 'Second Lady of the Mercians', but within six months Edward had deprived her of all
authority in Mercia and taken her into Wessex.
</item 7>

<item 8>
Falling Waters, West Virginia
Falling Waters is a census-designated place (CDP) on the Potomac River in Berkeley County, West Virginia. It is located along Williamsport Pike (US 11) north of
Martinsburg. According to the 2010 census, Falling Waters has a population of 876. An 1887 "Scientific American" article claimed that the first U.S. railroad
was built in Falling Waters in 1814.
</item 8>

<item 9>
Southampton
Southampton (i/saʊθˈæmptən, -hæmptən/) is the largest city in the ceremonial county of Hampshire on the south coast of England, and is situated 75 miles (121
km) south-west of London and 19 miles (31 km) north-west of Portsmouth. Southampton is a major port and the closest city to the New Forest. It lies at the
northernmost point of Southampton Water at the confluence of the River Test and River Itchen, with the River Hamble joining to the south of the urban area. The
city, which is a unitary authority, has an estimated population of 253,651. The city's name is sometimes abbreviated in writing to "So'ton" or "Soton", and a
resident of Southampton is called a Sotonian.
</item 9>

<item 10>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 10>

<item 11>
Werra Viaduct, Hedemünden
The Werra viaducts near Hedemünden, Germany are two bridges crossing the valley of the river Werra. They are located in southern Lower Saxony and provide
crossings for the A 7 motorway and the Hanover-Würzburg high-speed rail line. The bridges are located 33 metres apart from each other.
</item 11>

<item 12>
Newport News, Virginia
Newport News is included in the Hampton Roads metropolitan area. It is at the southeastern end of the Virginia Peninsula, on the northern shore of the James
River extending southeast from Skiffe's Creek along many miles of waterfront to the river's mouth at Newport News Point on the harbor of Hampton Roads. The area
now known as Newport News was once a part of Warwick County. Warwick County was one of the eight original shires of Virginia, formed by the House of Burgesses
in the British Colony of Virginia by order of King Charles I in 1634. The county was largely composed of farms and undeveloped land until almost 250 years
later.
</item 12>

<item 13>
Monongahela City Bridge
The Monongahela City Bridge spans the Monongahela River from the City of Monongahela in Washington County, Pennsylvania to Forward Township in Allegheny County,
Pennsylvania. It was constructed to replace a bridge which was 1/4 of a mile north of its location at First and Main Streets, and it opened to traffic in 1990.
</item 13>

<item 14>
Battle of the Chesapeake
The Battle of the Chesapeake, also known as the Battle of the Virginia Capes or simply the Battle of the Capes, was a crucial naval battle in the American
Revolutionary War that took place near the mouth of Chesapeake Bay on 5 September 1781. The combatants were a British fleet led by Rear Admiral Sir Thomas
Graves and a French fleet led by Rear Admiral Francois Joseph Paul, the Comte de Grasse. The battle was strategically decisive, in that it prevented the Royal
Navy from reinforcing or evacuating the forces of Lieutenant General Lord Cornwallis at Yorktown, Virginia. The French were able to achieve control of the sea
lanes against the British, allowing them to provide the Franco - American army with siege artillery and French reinforcements -- all of which proved decisive in
the Siege of Yorktown, effectively securing independence for the Thirteen Colonies.
</item 14>

<item 15>
Elm Street Stone Arch Bridge
The Elm Street Stone Arch Bridge is located along that street in Pine Hill, New York, United States. It is a short bridge built over Alton Creek in the early
20th century using stonemasonry techniques and an arch bridge design that had been employed in the Catskills since the 18th century, one. As one of the few
extant and intact bridges in that style in the region, it was listed on the National Register of Historic Places in 1996 along with the nearby Mill Street Stone
Arch Bridge. It is located in the Pine Hill Historic District.
</item 15>

<item 16>
Dartford Crossing
The Dartford-Thurrock River Crossing, commonly known as the Dartford Crossing and until 1991 the Dartford Tunnel, is a major road crossing of the River Thames
in England, carrying the A282 road between Dartford in Kent in the south and Thurrock in Essex in the north. It consists of two bored tunnels and the
cable-stayed Queen Elizabeth II Bridge. The only fixed road crossing of the Thames east of Greater London, it is the busiest estuarial crossing in the United
Kingdom, with an average daily use of over 130,000 vehicles. It opened in stages: the west tunnel in 1963, the east tunnel in 1980 and the bridge in 1991. The
crossing, although not officially designated a motorway, is considered part of the M25 motorway's route, using the tunnels northbound and bridge southbound.
Described as one of the most important road crossings in Britain, it suffers from heavy traffic and congestion.
</item 16>

<item 17>
Francis Scott Key Bridge (Baltimore)
The Francis Scott Key Bridge, also known as the Outer Harbor Bridge or simply the Key Bridge, is a steel arch-shaped continuous through truss bridge spanning
the Patapsco River in Baltimore, Maryland, USA. The main span of is the third longest span of any continuous truss in the world. It is also the longest bridge
in the Baltimore area.
</item 17>

<item 18>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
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
Bridge of Sighs
The Bridge of Sighs (Italian: Ponte dei Sospiri) is a bridge located in Venice, northern Italy. The enclosed bridge is made of white limestone, has windows with
stone bars, passes over the Rio di Palazzo, and connects the New Prison (Prigioni Nuove) to the interrogation rooms in the Doge's Palace. It was designed by
Antonio Contino (whose uncle Antonio da Ponte had designed the Rialto Bridge) and was built in 1600.
</item 20>

<item 21>
Thames Ditton
Thames Ditton is a suburban village by and on the River Thames, in the Elmbridge borough of Surrey, England. Apart from a large inhabited island in the river,
it lies on the southern bank, centred 12.2 miles (19.6 km) southwest of Charing Cross in central London. Thames Ditton is just outside Greater London but within
the Greater London Urban Area as defined by the Office for National Statistics. Its clustered village centre and shopping area on a winding High Street is
surrounded by housing, schools and sports areas. Its riverside faces the Thames Path and Hampton Court Palace Gardens and golf course in the London Borough of
Richmond upon Thames. Its most commercial area is spread throughout its conservation area and contains restaurants, cafés, shops and businesses.
</item 21>

<item 22>
Konrad Adenauer Bridge
The Konrad Adenauer Bridge (in German: Konrad-Adenauer-Brücke) is one of two road bridges crossing the Rhine between the German cities of Mannheim and
Ludwigshafen am Rhein. The other bridge is the Kurt Schumacher Bridge.
</item 22>

<item 23>
Hertfordshire
Hertfordshire is the county immediately north of London and is part of the East of England region, a mainly statistical unit. A significant minority of the
population across all districts are City of London commuters. To the east is Essex, to the west is Buckinghamshire and to the north are Bedfordshire and
Cambridgeshire.
</item 23>

<item 24>
Claridon, Marion County, Ohio
Claridon is an unincorporated community in Marion County, Ohio, United States. Claridon is located on Ohio State Route 95, east of Marion, between Marion and
Mt. Gilead. The community is served by River Valley Local School District.
</item 24>

<item 25>
Bridge in Clinton Township
Bridge in Clinton Township is a historic Pratt through truss bridge located in Clinton Township, Venango County, Pennsylvania. It was built by the Smith Bridge
Company of Toledo, Ohio in 1887. It measures and crosses the Scrubgrass Creek.
</item 25>

<item 26>
Coles Creek (Pennsylvania)
Coles Creek (also known as Cole's Creek) is a tributary of Fishing Creek, in Columbia County, Pennsylvania and Sullivan County, Pennsylvania, in the United
States. It is long and is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form
Fishing Creek. The creek is on the edge of Columbia County and parts of its watershed are in Luzerne County.
</item 26>

<item 27>
New York City
New York City is located on one of the world's largest natural harbors, and the boroughs of Manhattan and Staten Island are (primarily) coterminous with islands
of the same names, while Queens and Brooklyn are located at the west end of the larger Long Island, and The Bronx is located at the southern tip of New York
State's mainland. This situation of boroughs separated by water led to the development of an extensive infrastructure of bridges and tunnels. Nearly all of the
city's major bridges and tunnels are notable, and several have broken or set records.
</item 27>

<item 28>
Capital Bars
Capital Bars plc (formerly known as Break for the Border Group plc) is an Irish leisure company based in Dublin. Its core business is the acquisition,
development and operation of bars, hotels and restaurants, all based in Dublin city centre. Brothers Desmond and Liam O'Dwyer control the company as Joint
Managing Directors. After acquiring Capital Bars in 2001, the O’Dwyers took the company private the following year.
</item 28>

<item 29>
Southampton
The status of the town was changed by a later charter of Charles I by at once the formal separation from Portsmouth and the recognition of Southampton as a
county, In the charter dated 27 June 1640 the formal title of the town became 'The Town and County of the Town of Southampton'. These charters and Royal Grants,
of which there were many, also set out the governance and regulation of the town and port which remained the 'constitution' of the town until the local
government organisation of the later Victorian period which from about 1888 saw the setting up of County Councils across England and Wales and including
Hampshire County Council who now took on some of the function of Government in Southampton Town. In this regime, The Town and County of the Town of Southampton
also became a county borough with shared responsibility for aspects of local government. On 24 February 1964 the status changed again by a Charter of Elizabeth
II, creating the City and County of the City of Southampton.
</item 29>

<item 30>
North Holland
The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of
North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
</item 30>

<item 31>
Aurora Bridge
The Aurora Bridge (officially called the George Washington Memorial Bridge) is a cantilever and truss bridge that carries State Route 99 (Aurora Avenue North)
over the west end of Seattle's Lake Union and connects Queen Anne and Fremont. The bridge is located just east of the Fremont Cut, which itself is spanned by
the Fremont Bridge.
</item 31>

<item 32>
Calvin Coolidge Bridge
The Calvin Coolidge Memorial Bridge is a major crossing of the Connecticut River in western Massachusetts, connecting the towns of Northampton and Hadley. The
bridge carries Route 9 across the river, where it connects to Interstate 91. The bridge is a major bottleneck in Hampshire County—the only major hospital in the
county, Cooley-Dickinson, is located in Northampton on the western side of the bridge. The road approaching the bridge is known as Bridge St. in Northampton
(eastbound) and Russell St. in Hadley (westbound).
</item 32>

<item 33>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 33>

<item 34>
Shippingport, Pennsylvania
Shippingport is a borough in Beaver County, Pennsylvania, United States, located along the Ohio River. The population was 214 at the 2010 census.
</item 34>

<item 35>
Southampton
The River Test runs along the western border of the city, separating it from the New Forest. There are bridges over the Test from Southampton, including the
road and rail bridges at Redbridge in the south and the M27 motorway to the north. The River Itchen runs through the middle of the city and is bridged in
several places. The northernmost bridge, and the first to be built, is at Mansbridge, where the A27 road crosses the Itchen. The original bridge is closed to
road traffic, but is still standing and open to pedestrians and cyclists. The river is bridged again at Swaythling, where Woodmill Bridge separates the tidal
and non tidal sections of the river. Further south is Cobden Bridge which is notable as it was opened as a free bridge (it was originally named the Cobden Free
Bridge), and was never a toll bridge. Downstream of the Cobden Bridge is the Northam Railway Bridge, then the Northam Road Bridge, which was the first major
pre-stressed concrete bridge to be constructed in the United Kingdom. The southernmost, and newest, bridge on the Itchen is the Itchen Bridge, which is a toll
bridge.
</item 35>

<item 36>
Ledyard Bridge
The Ledyard Bridge crosses the Connecticut River to connect Hanover, New Hampshire to Norwich, Vermont. It is the third bridge at this crossing to bear the name
of the adventurer John Ledyard.
</item 36>

<item 37>
Delaware Route 404
Delaware Route 404 (DE 404) is a major state highway in Sussex County, Delaware that spans the width of the state. DE 404's western terminus is at the Maryland
border northwest of Bridgeville, where it continues as Maryland Route 404 (MD 404), and its eastern terminus is at the Five Points intersection with U.S. Route
9 (US 9), DE 1, and US 9 Business (US 9 Bus.). The route passes through rural areas as well as the towns of Bridgeville and Georgetown. DE 404 runs concurrent
with DE 18 from east of Bridgeville to Georgetown and with US 9 from Georgetown to Five Points. DE 404 has a business route, DE 404 Bus., that passes through
Bridgeville and a truck route, DE 404 Truck, that bypasses Georgetown. DE 404, along with MD 404, serves as a major route connecting the Chesapeake Bay Bridge
and the Baltimore-Washington Metropolitan Area with the Delaware Beaches.
</item 37>

<item 38>
Mamaroneck River
The Mamaroneck River is a freshwater stream located in Southern Westchester County, New York. The river forms in White Plains and Harrison and flows south
through Mamaroneck Town and Village, where it empties into Mamaroneck Harbor and Long Island Sound. The name of the river comes from a local native American
word meaning, "where the fresh water meets the salt water." The river flows into Long Island Sound.
</item 38>

<item 39>
Province of Maryland
The Province of Maryland was an English and later British colony in North America that existed from 1632 until 1776, when it joined the other twelve of the
Thirteen Colonies in rebellion against Great Britain and became the U.S. state of Maryland. Its first settlement and capital was St. Mary's City, in the
southern end of St. Mary's County, which is a peninsula in the Chesapeake Bay and is also bordered by four tidal rivers.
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
Imbaba Bridge
The Imbaba Bridge is a major railway bridge located in Cairo, Egypt across the Nile River. It is located about 935 kilometers downstream from Aswan Dam. Imbaba
Bridge is currently the only railway bridge across the Nile in Cairo. The current version of the bridge was built between 1912 and 1924 by the Belgian firm
Baume-Marpent.
</item 41>

<item 42>
Wami Bridge
Wami Bridge is a bridge in Tanzania that crosses the Wami River. It lies on the A14 highway between Chalinze and Segera junctions.
</item 42>

<item 43>
Taemas Bridge
The Taemas Bridge is a two-lane road bridge crossing the Murrumbidgee River in New South Wales, Australia. The bridge crosses on the river just before it enters
Lake Burrinjuck, which has been created by the Burrinjuck Dam. The bridge is a key part of the road between Yass and Wee Jasper, and from there, to Tumut. The
bridge is around 26 kilometres from Yass and 22 kilometres from Wee Jasper. The current bridge was completed in 1931 and is over 200 metres in length.
</item 43>

<item 44>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 44>

<item 45>
Blackfriars Railway Bridge
Blackfriars Railway Bridge is a railway bridge crossing the River Thames in London, between Blackfriars Bridge and the Millennium Bridge.
</item 45>

<item 46>
List of crossings of the Kiskiminetas River
This is a complete list of bridges and dams that span the Kiskiminetas River from its confluence at the Conemaugh River and Loyalhanna Creek to its mouth at the
Allegheny River.
</item 46>

<item 47>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 47>

<item 48>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 48>

<item 49>
Richmond, Virginia
The Richmond area also has two railroad stations served by Amtrak. Each station receives regular service from north of Richmond including Washington, D.C.,
Philadelphia, and New York. The suburban Staples Mill Road Station is located on a major north-south freight line and receives all service to and from all
points south including, Raleigh, Durham, Savannah, Newport News, Williamsburg and Florida. Richmond's only railway station located within the city limits, the
historic Main Street Station, was renovated in 2004. As of 2010, the station only receives trains headed to and from Newport News and Williamsburg due to track
layout. As a result, the Staples Mill Road station receives more trains and serves more passengers overall.
</item 49>

<item 50>
Marquette–Joliet Bridge
The Marquette–Joliet Bridge is a bridge crossing the Mississippi River, connecting Marquette, Iowa and Prairie du Chien, Wisconsin. Local residents refer to the
bridge as the Prairie Bridge or the Marquette Bridge; both terms are used equally.
</item 50>

<item 51>
Kaunas County
Kaunas County () is one of ten counties of Lithuania. It is in the centre of the country, and its capital is Kaunas. On 1 July 2010, the county administration
was abolished .
</item 51>

<item 52>
Cincinnati Southern Bridge
The Cincinnati Southern Bridge, officially the Cincinnati Southern Railroad Swinging Truss Bridge, is a swing bridge that carries the Norfolk Southern Railway
over the Ohio River between Cincinnati, Ohio and Ludlow, Kentucky in the United States. The bridge is composed of four through truss spans: a main span on the
northern side of the bridge, a currently unused swing span on the southern side, and two additional spans over the main shipping channels in the center of the
bridge. The bridge crosses the Ohio River just downstream from downtown Cincinnati, and can be seen clearly from the lower level of the nearby Brent Spence
Bridge.
</item 52>

<item 53>
Weber City, Virginia
Weber City is an incorporated town in Scott County, Virginia, United States. The population was 1,327 at the 2010 census. It is part of the Kingsport–Bristol
(TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as
the "Tri-Cities" region.
</item 53>

<item 54>
Richmond, Virginia
Richmond's original street grid, laid out in 1737, included the area between what are now Broad, 17th, and 25th Streets and the James River. Modern Downtown
Richmond is located slightly farther west, on the slopes of Shockoe Hill. Nearby neighborhoods include Shockoe Bottom, the historically significant and
low-lying area between Shockoe Hill and Church Hill, and Monroe Ward, which contains the Jefferson Hotel. Richmond's East End includes neighborhoods like
rapidly gentrifying Church Hill, home to St. John's Church, as well as poorer areas like Fulton, Union Hill, and Fairmont, and public housing projects like
Mosby Court, Whitcomb Court, Fairfield Court, and Creighton Court closer to Interstate 64.
</item 54>

<item 55>
Trammels, Missouri City, Texas
Trammels was an unincorporated area near State Highway 6 in eastern Fort Bend County. The one-time community was annexed by the municipality of Missouri City, a
Houston suburb. Trammels was located fourteen miles northeast of Richmond at the junction of a graded and drained road and Texas State Highway 6.
</item 55>

<item 56>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 56>

<item 57>
Sydney Harbour Bridge
Sydney Harbour Bridge Coordinates 33 ° 51 ′ 08 ''S 151 ° 12 ′ 38'' E ﻿ / ﻿ 33.85222 ° S 151.21056 ° E ﻿ / - 33.85222; 151.21056 Coordinates: 33 ° 51 ′ 08 ''S
151 ° 12 ′ 38'' E ﻿ / ﻿ 33.85222 ° S 151.21056 ° E ﻿ / - 33.85222; 151.21056 Carries Bradfield Highway North Shore railway line 1 pedestrian way 1 cycleway
Crosses Port Jackson (Sydney Harbour) Locale Sydney, Australia (Map) Official name Sydney Harbour Bridge Owner Government of New South Wales Maintained by Roads
and Maritime Services Heritage status Historic listed place Australian Heritage Database 105888 Preceded by Gladesville Bridge Characteristics Design Through
arch bridge Total length 1,149 m (3,770 ft) Width 48.8 m (160 ft) Height 134 m (440 ft) Longest span 503 m (1,650 ft) No. of spans Clearance below 49 m (161 ft)
at mid-span No.
</item 57>

<item 58>
Willimansett Bridge
The Willimansett Bridge is a steel truss bridge over the Connecticut River located between Chicopee, Massachusetts and Holyoke, Massachusetts. It carries
Massachusetts state routes 116 and 141.
</item 58>

<item 59>
Richmond Bridge, London
Richmond Bridge is an 18th-century stone arch bridge that crosses the River Thames at Richmond, connecting the two halves of the present-day London Borough of
Richmond upon Thames. It was designed by James Paine and Kenton Couse.
</item 59>

<item 60>
Delaware Memorial Bridge
The Delaware Memorial Bridge is a twin suspension bridge crossing the Delaware River. The toll bridges carry Interstate 295 and U.S. Route 40 between Delaware
and New Jersey. The bridge was designed by the firm known today as HNTB with consulting help from engineer Othmar Ammann, whose other designs include the Walt
Whitman Bridge (which is similar in appearance, except for the fact that it is a single span) and Verrazzano-Narrows Bridge. It is also one of only two
crossings of the Delaware River with both U.S. Highway and Interstate Highway designations, the other being the Benjamin Franklin Bridge.
</item 60>

<item 61>
Lancaster Crossing
Lancaster Crossing, also known as Indian Ford, Pecos Crossing, Solomon's Ford, Crossing of the Pecos, Crossing Rio Pecos, Ferry of the Pecos, and Ford Canyon
Crossing, is an historic ford and ferry on the Pecos River, between Crockett County and Pecos County just southeast of Sheffield, Texas. Named after nearby Fort
Lancaster, it is one of the few natural fords on the Pecos River, otherwise known for its steep banks that made crossing difficult.
</item 61>

<item 62>
Cumberland River
Although the Cumberland River basin is predominantly rural, there are also some large cities on the river, including Nashville and Clarksville, both in
Tennessee. In addition, the river system has been extensively developed for flood control, with major dams impounding both the main stem and many of its
important tributaries.
</item 62>

<item 63>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 63>

<item 64>
San Luis Bridge
The San Luis Bridge, also known as State Bridge or Bridge over Culebra Creek, is a historic open spandrel arch bridge that crosses Culebra Creek in San Luis,
Colorado. It was built in 1911 as a road bridge, but now serves pedestrian traffic. It is listed on the National Register of Historic Places.
</item 64>

<item 65>
Hartford Bridge, Cheshire
The Hartford Bridge, or Blue Bridge, is a single-span road bridge crossing the River Weaver at Hartford, Cheshire in England. The bridge is located on the A556
as part of the Northwich bypass.
</item 65>

<item 66>
John T. Loughran Bridge
The John T. Loughran Bridge carries U.S. Route 9W (US 9W) over Rondout Creek between Kingston and Port Ewen, New York, United States. It also crosses over Ferry
Street on the Kingston side. It is located just downriver from the historic Kingston-Port Ewen Suspension Bridge, which carried 9W until the Loughran Bridge was
constructed. It is just upriver from where the Rondout empties into the Hudson River.
</item 66>

<item 67>
Carroll Lee Cropper Bridge
The Carroll Lee Cropper Bridge is a continuous steel arch-shaped truss bridge over the Ohio River between Indiana and Kentucky. Built in 1977, the four-lane
arched truss span provides a western Ohio River crossing for the Interstate 275 beltway around the Cincinnati area. The section of Interstate 275 on the Cropper
bridge is the only Interstate highway in the Cincinnati, Ohio area that goes between Indiana and Kentucky. The bridge is the only highway bridge crossing for
west of the Cincinnati downtown area. The Markland Locks and Dam, which carries Indiana State Road 101 and Kentucky Route 1039, is south and west of the Cropper
Bridge.
</item 67>

<item 68>
Royal Albert Bridge
The Royal Albert Bridge was designed by Isambard Kingdom Brunel. Surveying started in 1848 and construction commenced in 1854. The first main span was
positioned in 1857 and the completed bridge was opened by Prince Albert on 2 May 1859. Brunel died later that year and his name was then placed above the
portals at either end of the bridge as a memorial. Work was carried out during the twentieth century to replace the approach spans and strengthen the main
spans. It has attracted sightseers since its construction and has appeared in many paintings, photographs, guidebooks, postage stamps and on the UK £2 coin.
Anniversary celebrations took place in 1959 and 2009.
</item 68>

<item 69>
Bridge of the Gods (land bridge)
The Bridge of the Gods was a natural dam created by the Bonneville Slide, a major landslide that dammed the Columbia River near present-day Cascade Locks,
Oregon in the Pacific Northwest of the United States. The river eventually breached the bridge and washed much of it away, but the event is remembered in local
legends of the Native Americans as the "Bridge of the Gods".
</item 69>

<item 70>
Tappan Zee Bridge (2017–present)
The New Tappan Zee Bridge, also known as the New NY Bridge and officially named the Governor Mario M. Cuomo Bridge after the late former governor Mario Cuomo,
is a twin cable - stayed bridge being built to replace the current original Tappan Zee Bridge over New York's Hudson River. The new bridges are to the north of
and roughly parallel to the existing Tappan Zee Bridge, and cross the Hudson River in a parallel east - to - west direction. In the final configuration, the
north span will carry the northbound traffic of I - 87, westbound traffic of I - 287, and a bicycle / pedestrian path, with the south span that will carry
southbound and eastbound traffic of I - 87 and I - 287, respectively. Construction began in 2013, and at 1: 36 A.M. on August 26, 2017, the north span
officially opened to westbound traffic. Eastbound traffic was switched onto the same span on October 6, 2017.
</item 70>

<item 71>
Hochdonn High Bridge
The Hochdonn High Bridge ("Hochbrücke Hochdonn" in German) is a railway bridge in the Marsh Railway crossing the Kiel Canal near Hochdonn, Germany. It is a
riveted steel bridge, "exposed to extreme railway traffic".
</item 71>

<item 72>
Capital of the Netherlands
Although the proper legal status of Amsterdam as capital of the Netherlands is of recent date, the city has been uniformly recognised as capital ever since
1814. This is partly because it is a Royal City, used not only for the inauguration of kings, but also for royal weddings (note though that royal burials take
place in Delft), and also because of its dominant position in Dutch history. From the end of the 16th century the city grew rapidly to become the largest and
most powerful city in the Netherlands and the main centre of trade, commerce, finance and culture.
</item 72>

<item 73>
Hammersley Fork
Hammersley Fork (also known as Hammersley Fork Creek) is a tributary of Kettle Creek in Potter County and Clinton County, Pennsylvania, in the United States. It
is approximately long and flows through Warton Township in Potter County and Leidy Township in Clinton County. The watershed of the stream has an area of . The
main rock formation in the watershed is the Pottsville Formation. A number of bridges cross the stream.
</item 73>

<item 74>
Warren Covered Bridge
The Warren Covered Bridge is a wooden covered bridge that crosses the Mad River in Warren, Vermont on Covered Bridge Road. It was listed on the National
Register of Historic Places in 1974.
</item 74>

<item 75>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 75>

<item 76>
Shark River Inlet
The Shark River Inlet is an inlet that connects the Atlantic Ocean with the Shark River, located entirely in Monmouth County, New Jersey, United States. The
Shark River Inlet acts as a border between the towns of Belmar and Avon-by-the-Sea at the Atlantic Ocean. The Shark River Inlet is the only river inlet
exclusively in Monmouth County that drains directly into the Atlantic Ocean; the Shrewsbury and Navesink rivers drain into Sandy Hook Bay (part of the much
larger Lower New York Bay), and the Manasquan River is shared with Ocean County.
</item 76>

<item 77>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 77>

<item 78>
Confederation Bridge
The Confederation Bridge (French: Pont de la Confédération) spans the Abegweit Passage of Northumberland Strait. It links Prince Edward Island with mainland New
Brunswick, Canada. Before its official naming, Prince Edward Islanders often referred to the bridge as the ``Fixed Link ''. Construction took place from October
1993 to May 1997 and cost C $1.3 billion. The 12.9 - kilometre (8 mi) bridge opened on May 31, 1997.
</item 78>

<item 79>
York, Upper Canada
The Town of York was the second capital of the district of Upper Canada and the predecessor to Toronto (1834). It was established in 1793 by Lieutenant -
Governor John Graves Simcoe as a ``temporary ''location for the capital of Upper Canada, while he made plans to build a capital near today's London, Ontario.
Simcoe renamed the location York after Prince Frederick, Duke of York and Albany, George III's second son. Simcoe gave up his plan to build a capital at London,
and York became the permanent capital of Upper Canada on February 1, 1796. That year Simcoe returned to Britain and was temporarily replaced by Peter Russell.
</item 79>

<item 80>
Kensington Canal
The Kensington Canal was a canal, about two miles long, opened in 1828 in London from the River Thames on the parish boundary between Chelsea and Fulham, along
the line of Counter's Creek, to a basin near Warwick Road in Kensington. It had one lock near the Kensington Basin and wharves on the Fulham side, south of
Lillie bridge. It was not commercially successful, and was purchased by a railway company, which laid a line along the route of the canal on the Fulham side. A
second railway line followed in the filled-in littoral of the canal, thus one became London Underground's Wimbledon branch and the other, the West London Line.
</item 80>

<item 81>
Assut de l'Or Bridge
The Assut de l'Or Bridge (Valencian: "Pont de l'Assut de l'Or", Spanish: "Puente de la Presa del Oro") is a white single-pylon cable-stayed bridge in Valencia,
Spain designed by Valencian architect and civil engineer Santiago Calatrava and completed in December 2008. The name "l'Assut de l'Or" is Valencian for "the Dam
of the Gold" and refers to a dam that was located nearby, although locally it is referred to as "El Jamonero" (The Ham Holder) or "Pont de l'Arpa", Spanish:
"Puente del Arpa" (The Harp Bridge). Calatrava called it the Serreria Bridge.
</item 81>

<item 82>
Richmond, Virginia
Richmond city government consists of a city council with representatives from nine districts serving in a legislative and oversight capacity, as well as a
popularly elected, at-large mayor serving as head of the executive branch. Citizens in each of the nine districts elect one council representative each to serve
a four-year term. Beginning with the November 2008 election Council terms was lengthened to 4 years. The city council elects from among its members one member
to serve as Council President and one to serve as Council Vice President. The city council meets at City Hall, located at 900 E. Broad St., 2nd Floor, on the
second and fourth Mondays of every month, except August.
</item 82>

<item 83>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 83>

<item 84>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 84>

<item 85>
Sauk Rapids Regional Bridge
The Sauk Rapids Regional Bridge is a bridge spanning the Mississippi River in the U. S. city of Sauk Rapids, Minnesota. Construction began on September 26,
2005; the bridge was completed in September 2007 and opened to traffic on October 23, 2007. The official dedication and ribbon-cutting ceremony took place on
November 16, 2007. The bridge replaced the former Sauk Rapids Bridge, located a short distance downriver, which was demolished in the fall and winter of
2007-2008.
</item 85>

<item 86>
Jennings Randolph Bridge
The Jennings Randolph Bridge, built in 1977, is the largest Pratt truss bridge in North America. It spans over the Ohio River between Chester, West Virginia and
East Liverpool, Ohio. The bridge is located on U.S. Route 30 and is named after U.S. Senator Jennings Randolph (D-WV). It replaced the 1897 Chester Bridge.
</item 86>

<item 87>
I-35W Mississippi River bridge
The I-35W Mississippi River bridge (officially known as Bridge 9340) was an eight-lane, steel truss arch bridge that carried Interstate 35W across the Saint
Anthony Falls of the Mississippi River in Minneapolis, Minnesota, United States. The bridge opened in 1967 and was Minnesota's third busiest, carrying 140,000
vehicles daily. It had a catastrophic failure during the evening rush hour on August 1, 2007, killing 13 people and injuring 145. The NTSB cited a design flaw
as the likely cause of the collapse, noting that a too-thin gusset plate ripped along a line of rivets, and additional weight on the bridge at the time
contributed to the catastrophic failure.
</item 87>

<item 88>
West Hickory Bridge
The West Hickory Bridge is a girder bridge that carries Pennsylvania Route 127 across the Allegheny River in rural Forest County, Pennsylvania. Spanning the
river between Harmony Township and Hickory Township, it is named for the village of West Hickory.
</item 88>

<item 89>
Bulkeley Bridge
The Bulkeley Bridge (also known as Hartford Bridge, Bridge No. 980A) is the oldest of three highway bridges over the Connecticut River in Hartford, Connecticut.
A stone arch bridge composed of nine spans, the bridge carries Interstate 84, U.S. Route 6, and U.S. Route 44 across the river, connecting Hartford to East
Hartford. As of 2005 the bridge carried an average daily traffic of 142,500 cars. The arches are mounted on stone piers, and vary in length from to ; the total
length of the bridge is .
</item 89>

<item 90>
Petroleum Street Bridge
The Petroleum Street Bridge is a girder bridge connecting the North Side and South Side neighborhoods of Oil City, Pennsylvania and crosses the Allegheny River.
The bridge sits just downstream from the confluence of Oil Creek and the Allegheny River. The 1995 structure carries two lanes of U.S. Route 62 and was built
during a decade of major refurbishments of Upper Allegheny crossings. Previously, a 1910 truss bridge stood on the site; this structure replaced an earlier
wooden bridge.
</item 90>

<item 91>
Diehls Covered Bridge
The Diehls Covered Bridge, also known as Turner's Bridge, is a historic wooden covered bridge located at Harrison Township in Bedford County, Pennsylvania. It
is a , Burr Truss bridge with a shallow gable roof, constructed in 1892. It crosses the Raystown Branch Juniata River. It is one of 15 historic covered bridges
in Bedford County.
</item 91>

<item 92>
Frozen Run
Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township.
The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of
the watershed are impaired due to siltation. The stream has several unnamed tributaries.
</item 92>

<item 93>
General William C. Westmoreland Bridge
The General William C. Westmoreland Bridge connects the city of North Charleston with the West Ashley area of Charleston in South Carolina. Composed of twin
spans, it carries two lanes of Interstate 526 in each direction across the Ashley River and the surrounding marshes. It is often referred to as simply the
"Westmoreland Bridge".
</item 93>

<item 94>
Kexholm County
Kexholm County (, ) was a county of the Swedish Empire from 1634 to 1721, when the southern part was ceded to the Russian Empire in the Treaty of Nystad. The
capital of the county was Kexholm (), which today is Priozersk.
</item 94>

<item 95>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 95>

<item 96>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 96>

<item 97>
Plymouth
Plymouth lies between the River Plym to the east and the River Tamar to the west; both rivers flow into the natural harbour of Plymouth Sound. Since 1967, the
unitary authority of Plymouth has included the, once independent, towns of Plympton and Plymstock which lie along the east of the River Plym. The River Tamar
forms the county boundary between Devon and Cornwall and its estuary forms the Hamoaze on which is sited Devonport Dockyard.
</item 97>

<item 98>
Tappan Zee Bridge (2017–present)
Eastbound traffic was switched onto the same span on October 6, 2017. Tappan Zee Constructers are currently demolishing the old bridge and completing the south
span, which eastbound traffic will use once complete. Both spans are expected to be operational by June 15, 2018.
</item 98>

<item 99>
Minneapolis BNSF Rail Bridge
Minneapolis BNSF Rail Bridge is a combination plate girder bridge and truss bridge that spans the main channel of the Mississippi River between downtown
Minneapolis, Minnesota and Nicollet Island in Minneapolis. It is located adjacent to the current Federal Reserve Bank of Minneapolis.
</item 99>

<item 100>
Senator Robert D. Fleming Bridge
The Senator Robert D. Fleming Bridge, commonly known as the 62nd Street Bridge, is a truss bridge that carries Pennsylvania Route 8 across the Allegheny River
between the Pittsburgh neighborhoods of Morningside and Lawrenceville and Sharpsburg, Pennsylvania.
</item 100>
=== END ITEM id=893cf2971a1b9c74 ===
