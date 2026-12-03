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

=== ITEM id=6060379a7e55c166 ===
Gold sentences and facts:
Sentence 0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 0.0: The history of Sacramento, California began with its founding by Samuel Brannan and John Augustus Sutter, Jr.
  Fact 0.1: Sacramento was founded in 1848.
  Fact 0.2: Sacramento was founded around an embarcadero.
  Fact 0.3: John Sutter, Sr. constructed the embarcadero.
  Fact 0.4: The embarcadero is at the confluence of the American and Sacramento Rivers.
  Fact 0.5: John Sutter, Sr. constructed the embarcadero a few years before the founding of Sacramento.
Sentence 1: The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
  Fact 1.0: The Shakespeare Bridge is in the Franklin Hills section of Los Angeles, California.
  Fact 1.1: The Shakespeare Bridge was built in 1926.
  Fact 1.2: The Shakespeare Bridge is made of concrete.
  Fact 1.3: The Shakespeare Bridge is decorated in a Gothic style.
  Fact 1.4: The Shakespeare Bridge was named after playwright William Shakespeare.
  Fact 1.5: The Shakespeare Bridge was later designated a Los Angeles Historic-Cultural Monument, #126, in 1974.
Sentence 2: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 2.0: In March 1848, rumors of the discovery of gold were confirmed by San Francisco newspaper publisher and merchant Samuel Brannan.
  Fact 2.1: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 2.2: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 2.3: Brannan shouted 'Gold! Gold! Gold from the American River!'
Sentence 3: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 3.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA.
  Fact 3.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 3.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 3.3: Rio Linda High School was formerly part of the Grant Unified School District.

Retrieved items:
<item 1>
Bridge of Scarlet Leaves
Bridge of Scarlet Leaves is a 2012 novel by Kristina McMorris, set during the Japanese American internment of World War II. McMorris has stated that she was
inspired to write the book due to her own mixed heritage and decided to call the book "Bridge of Scarlet Leaves" after reading a Japanese haiku.
</item 1>

<item 2>
Upper Town, California
Upper Town is an unincorporated community in Mono County, California. It is located about northeast of Bridgeport, at an elevation of 8061 feet (2457 m).
</item 2>

<item 3>
Henry Haight
Henry Haight (1820–1869) was an American exchange banker and pioneer. He was the manager of the Banking House of Page, Bacon & Co. in San Francisco during the
California gold rush era.
</item 3>

<item 4>
Ledyard Bridge
The Ledyard Bridge crosses the Connecticut River to connect Hanover, New Hampshire to Norwich, Vermont. It is the third bridge at this crossing to bear the name
of the adventurer John Ledyard.
</item 4>

<item 5>
Willimansett Bridge
The Willimansett Bridge is a steel truss bridge over the Connecticut River located between Chicopee, Massachusetts and Holyoke, Massachusetts. It carries
Massachusetts state routes 116 and 141.
</item 5>

<item 6>
Petroleum Street Bridge
The Petroleum Street Bridge is a girder bridge connecting the North Side and South Side neighborhoods of Oil City, Pennsylvania and crosses the Allegheny River.
The bridge sits just downstream from the confluence of Oil Creek and the Allegheny River. The 1995 structure carries two lanes of U.S. Route 62 and was built
during a decade of major refurbishments of Upper Allegheny crossings. Previously, a 1910 truss bridge stood on the site; this structure replaced an earlier
wooden bridge.
</item 6>

<item 7>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 7>

<item 8>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 8>

<item 9>
Bridge of the Gods (land bridge)
The Bridge of the Gods was a natural dam created by the Bonneville Slide, a major landslide that dammed the Columbia River near present-day Cascade Locks,
Oregon in the Pacific Northwest of the United States. The river eventually breached the bridge and washed much of it away, but the event is remembered in local
legends of the Native Americans as the "Bridge of the Gods".
</item 9>

<item 10>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 10>

<item 11>
William Shakespeare
William Shakespeare was the son of John Shakespeare, an alderman and a successful glover (glove-maker) originally from Snitterfield, and Mary Arden, the
daughter of an affluent landowning farmer. He was born in Stratford-upon-Avon and baptised there on 26 April 1564. His actual date of birth remains unknown, but
is traditionally observed on 23 April, Saint George's Day. This date, which can be traced to a mistake made by an 18th-century scholar, has proved appealing to
biographers because Shakespeare died on the same date in 1616. He was the third of eight children, and the eldest surviving son.
</item 11>

<item 12>
Bridge in Clinton Township
Bridge in Clinton Township is a historic Pratt through truss bridge located in Clinton Township, Venango County, Pennsylvania. It was built by the Smith Bridge
Company of Toledo, Ohio in 1887. It measures and crosses the Scrubgrass Creek.
</item 12>

<item 13>
Southampton
The River Test runs along the western border of the city, separating it from the New Forest. There are bridges over the Test from Southampton, including the
road and rail bridges at Redbridge in the south and the M27 motorway to the north. The River Itchen runs through the middle of the city and is bridged in
several places. The northernmost bridge, and the first to be built, is at Mansbridge, where the A27 road crosses the Itchen. The original bridge is closed to
road traffic, but is still standing and open to pedestrians and cyclists. The river is bridged again at Swaythling, where Woodmill Bridge separates the tidal
and non tidal sections of the river. Further south is Cobden Bridge which is notable as it was opened as a free bridge (it was originally named the Cobden Free
Bridge), and was never a toll bridge. Downstream of the Cobden Bridge is the Northam Railway Bridge, then the Northam Road Bridge, which was the first major
pre-stressed concrete bridge to be constructed in the United Kingdom. The southernmost, and newest, bridge on the Itchen is the Itchen Bridge, which is a toll
bridge.
</item 13>

<item 14>
Shakespeare Wallah
Shakespeare Wallah is a 1965 Merchant Ivory Productions film. The story and screenplay are by Ruth Prawer Jhabvala, about a travelling family theatre troupe of
English actors in India, who perform Shakespeare plays in towns across India, amidst a dwindling demand for their work and the rise of Bollywood. Madhur Jaffrey
won the Silver Bear for Best Actress at the 15th Berlin International Film Festival for her performance. The music was composed by Satyajit Ray.
</item 14>

<item 15>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 15>

<item 16>
Cincinnati Southern Bridge
The Cincinnati Southern Bridge, officially the Cincinnati Southern Railroad Swinging Truss Bridge, is a swing bridge that carries the Norfolk Southern Railway
over the Ohio River between Cincinnati, Ohio and Ludlow, Kentucky in the United States. The bridge is composed of four through truss spans: a main span on the
northern side of the bridge, a currently unused swing span on the southern side, and two additional spans over the main shipping channels in the center of the
bridge. The bridge crosses the Ohio River just downstream from downtown Cincinnati, and can be seen clearly from the lower level of the nearby Brent Spence
Bridge.
</item 16>

<item 17>
Hartford Bridge, Cheshire
The Hartford Bridge, or Blue Bridge, is a single-span road bridge crossing the River Weaver at Hartford, Cheshire in England. The bridge is located on the A556
as part of the Northwich bypass.
</item 17>

<item 18>
Aurora Bridge
The Aurora Bridge (officially called the George Washington Memorial Bridge) is a cantilever and truss bridge that carries State Route 99 (Aurora Avenue North)
over the west end of Seattle's Lake Union and connects Queen Anne and Fremont. The bridge is located just east of the Fremont Cut, which itself is spanned by
the Fremont Bridge.
</item 18>

<item 19>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 19>

<item 20>
Gold Creek, Idaho
Gold Creek is an unincorporated community in Shoshone County, Idaho, United States. Gold Creek is located on the St. Joe River southeast of Wallace.
</item 20>

<item 21>
San Luis Bridge
The San Luis Bridge, also known as State Bridge or Bridge over Culebra Creek, is a historic open spandrel arch bridge that crosses Culebra Creek in San Luis,
Colorado. It was built in 1911 as a road bridge, but now serves pedestrian traffic. It is listed on the National Register of Historic Places.
</item 21>

<item 22>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 22>

<item 23>
Cascade City
Cascade City or Cascade was a Canadian Pacific Railway construction era boom town in the Boundary Country of the West Kootenay region of British Columbia,
Canada. Because of its location near the Canada–United States border, it was also called the "Gateway to the Boundary Country".
</item 23>

<item 24>
Marquette–Joliet Bridge
The Marquette–Joliet Bridge is a bridge crossing the Mississippi River, connecting Marquette, Iowa and Prairie du Chien, Wisconsin. Local residents refer to the
bridge as the Prairie Bridge or the Marquette Bridge; both terms are used equally.
</item 24>

<item 25>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 25>

<item 26>
John T. Loughran Bridge
The John T. Loughran Bridge carries U.S. Route 9W (US 9W) over Rondout Creek between Kingston and Port Ewen, New York, United States. It also crosses over Ferry
Street on the Kingston side. It is located just downriver from the historic Kingston-Port Ewen Suspension Bridge, which carried 9W until the Loughran Bridge was
constructed. It is just upriver from where the Rondout empties into the Hudson River.
</item 26>

<item 27>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 27>

<item 28>
Monongahela City Bridge
The Monongahela City Bridge spans the Monongahela River from the City of Monongahela in Washington County, Pennsylvania to Forward Township in Allegheny County,
Pennsylvania. It was constructed to replace a bridge which was 1/4 of a mile north of its location at First and Main Streets, and it opened to traffic in 1990.
</item 28>

<item 29>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 29>

<item 30>
Bridge of Sighs
The Bridge of Sighs (Italian: Ponte dei Sospiri) is a bridge located in Venice, northern Italy. The enclosed bridge is made of white limestone, has windows with
stone bars, passes over the Rio di Palazzo, and connects the New Prison (Prigioni Nuove) to the interrogation rooms in the Doge's Palace. It was designed by
Antonio Contino (whose uncle Antonio da Ponte had designed the Rialto Bridge) and was built in 1600.
</item 30>

<item 31>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 31>

<item 32>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 32>

<item 33>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 33>

<item 34>
Richmond Bridge, London
Richmond Bridge is an 18th-century stone arch bridge that crosses the River Thames at Richmond, connecting the two halves of the present-day London Borough of
Richmond upon Thames. It was designed by James Paine and Kenton Couse.
</item 34>

<item 35>
Senator Robert D. Fleming Bridge
The Senator Robert D. Fleming Bridge, commonly known as the 62nd Street Bridge, is a truss bridge that carries Pennsylvania Route 8 across the Allegheny River
between the Pittsburgh neighborhoods of Morningside and Lawrenceville and Sharpsburg, Pennsylvania.
</item 35>

<item 36>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 36>

<item 37>
Melbourne
The discovery of gold in Victoria in mid 1851 led to the Victorian gold rush, and Melbourne, which served as the major port and provided most services for the
region, experienced rapid growth. Within months, the city's population had increased by nearly three-quarters, from 25,000 to 40,000 inhabitants. Thereafter,
growth was exponential and by 1865, Melbourne had overtaken Sydney as Australia's most populous city. Additionally, Melbourne along with the Victorian regional
cities of Ballarat and Geelong became the wealthiest cities in the world during the Gold Rush era.
</item 37>

<item 38>
Gold Hill Township, Gallatin County, Illinois
Gold Hill Township is one of ten townships in Gallatin County, Illinois, USA. As of the 2010 census, its population was 1,708 and it contained 811 housing
units.
</item 38>

<item 39>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 39>

<item 40>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 40>

<item 41>
Snettisham, Juneau
Snettisham is a locale and former populated place in the City and Borough of Juneau, Alaska, United States. Based on the mainland coast of Stephens Passage, it
is southeast of the city of Juneau. The area was named by George Vancouver in 1794; the bay on which Snettisham was located (Port Snettisham) was named for the
town of Snettisham in England. It was established as a gold- and silver-mining camp around 1895, its operations being linked to those in the immediate Juneau
area, and it remained a small harbor village until 1926. The United States Department of the Treasury designated Snettisham as one of several of Alaska's
"special" landing places for vessels carrying "coal, salt, railroad iron, and other like items in bulk". The designation was meant to encourage the construction
of facilities to accommodate these shipments, thus stimulating creation and growth of local businesses.
</item 41>

<item 42>
Minneapolis BNSF Rail Bridge
Minneapolis BNSF Rail Bridge is a combination plate girder bridge and truss bridge that spans the main channel of the Mississippi River between downtown
Minneapolis, Minnesota and Nicollet Island in Minneapolis. It is located adjacent to the current Federal Reserve Bank of Minneapolis.
</item 42>

<item 43>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 43>

<item 44>
Assut de l'Or Bridge
The Assut de l'Or Bridge (Valencian: "Pont de l'Assut de l'Or", Spanish: "Puente de la Presa del Oro") is a white single-pylon cable-stayed bridge in Valencia,
Spain designed by Valencian architect and civil engineer Santiago Calatrava and completed in December 2008. The name "l'Assut de l'Or" is Valencian for "the Dam
of the Gold" and refers to a dam that was located nearby, although locally it is referred to as "El Jamonero" (The Ham Holder) or "Pont de l'Arpa", Spanish:
"Puente del Arpa" (The Harp Bridge). Calatrava called it the Serreria Bridge.
</item 44>

<item 45>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 45>

<item 46>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 46>

<item 47>
Carroll Lee Cropper Bridge
The Carroll Lee Cropper Bridge is a continuous steel arch-shaped truss bridge over the Ohio River between Indiana and Kentucky. Built in 1977, the four-lane
arched truss span provides a western Ohio River crossing for the Interstate 275 beltway around the Cincinnati area. The section of Interstate 275 on the Cropper
bridge is the only Interstate highway in the Cincinnati, Ohio area that goes between Indiana and Kentucky. The bridge is the only highway bridge crossing for
west of the Cincinnati downtown area. The Markland Locks and Dam, which carries Indiana State Road 101 and Kentucky Route 1039, is south and west of the Cropper
Bridge.
</item 47>

<item 48>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 48>

<item 49>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 49>

<item 50>
Jennings Randolph Bridge
The Jennings Randolph Bridge, built in 1977, is the largest Pratt truss bridge in North America. It spans over the Ohio River between Chester, West Virginia and
East Liverpool, Ohio. The bridge is located on U.S. Route 30 and is named after U.S. Senator Jennings Randolph (D-WV). It replaced the 1897 Chester Bridge.
</item 50>
=== END ITEM id=6060379a7e55c166 ===

=== ITEM id=3e249e5b9dc8a4b4 ===
Gold sentences and facts:
Sentence 0: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 0.0: Charles Mingus was born in Nogales, Arizona.
  Fact 0.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 0.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 0.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 0.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 0.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 0.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 0.7: Charles Mingus's ancestors included German American, African American, and Native American people.
Sentence 1: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 1.0: The Tucson metro area is served by many local television stations.
  Fact 1.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 1.2: The Tucson DMA has 433,310 homes.
  Fact 1.3: The Tucson DMA's 433,310 homes are 0.39% of the total U.S.
  Fact 1.4: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 1.5: The major television networks serving Tucson include KVOA 4 (NBC).
  Fact 1.6: The major television networks serving Tucson include KGUN 9 (ABC).
  Fact 1.7: The major television networks serving Tucson include KMSB-TV 11 (Fox).
  Fact 1.8: The major television networks serving Tucson include KOLD-TV 13 (CBS).
  Fact 1.9: The major television networks serving Tucson include KTTU 18 (My Network TV).
  Fact 1.10: The major television networks serving Tucson include KWBA 58 (The CW).
  Fact 1.11: KUAT-TV 6 is a PBS affiliate run by the University of Arizona.
  Fact 1.12: KUAS 27 is a sister station of KUAT-TV 6.
Sentence 2: Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix. It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
  Fact 2.0: Tucson is located 118 mi (190 km) southeast of Phoenix.
  Fact 2.1: Tucson is located 60 mi (97 km) north of the United States–Mexico border.
  Fact 2.2: The 2010 United States Census put Tucson's population at 520,116.
  Fact 2.3: The 2010 United States Census put the Tucson metropolitan area population at 980,263.
  Fact 2.4: In 2009, Tucson ranked as the 32nd largest city in the United States.
  Fact 2.5: In 2009, Tucson ranked as the 52nd largest metropolitan area in the United States.
  Fact 2.6: Tucson is a major city in the Arizona Sun Corridor.
  Fact 2.7: Tucson is the largest city in southern Arizona.
  Fact 2.8: Tucson is the second largest city in Arizona, after Phoenix.
  Fact 2.9: Tucson is the largest city in the area of the Gadsden Purchase.
  Fact 2.10: As of 2015, the Greater Tucson Metro area had exceeded a population of 1 million.
Sentence 3: Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on three of the cuts and playing piano throughout.
  Fact 3.0: Oh Yeah is a 1962 album by jazz musician Charles Mingus.
  Fact 3.1: Oh Yeah was recorded in 1961.
  Fact 3.2: On Oh Yeah, Charles Mingus, the leader, sings on three of the cuts.
  Fact 3.3: On Oh Yeah, Charles Mingus plays piano throughout.
  Fact 3.4: Charles Mingus is mainly known as a bassist and composer.

Retrieved items:
<item 1>
Oh Yeah (Charles Mingus album)
Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on
three of the cuts and playing piano throughout.
</item 1>

<item 2>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 2>

<item 3>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 3>

<item 4>
Tom Flannery
Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of
the most gifted songwriters to emerge at the turn of the century."
</item 4>

<item 5>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 5>

<item 6>
WYYU
WYYU FM 104.5 ("Mixx 104-5", pronounced "mix one oh four five") is a radio station broadcasting an adult contemporary music format, and licensed to serve
Dalton, Georgia, United States. The station is owned by North Georgia Radio Group, L.P. and features programming from CBS Radio and Westwood One.
</item 6>

<item 7>
Yo Yo Honey Singh
Hirdesh Singh (born 15 March 1983), better known by his stage name Yo Yo Honey Singh or Honey Singh, is an Indian music producer, Indi - pop singer and film
actor. He started as a session and recording artist, and became a Bhangra music producer. He has also begun to produce music for Bollywood films.
</item 7>

<item 8>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 8>

<item 9>
Show Your Bones
Show Your Bones is the second studio album by American indie rock band Yeah Yeah Yeahs, released on March 22, 2006 by Interscope Records. The album was
nominated for a Grammy Award for Best Alternative Music Album in 2007.
</item 9>

<item 10>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 10>
=== END ITEM id=3e249e5b9dc8a4b4 ===

=== ITEM id=5cd124e0b24b98f6 ===
Gold sentences and facts:
Sentence 0: Actor Character (s) Tom Kenny SpongeBob SquarePants Gary the Snail French Narrator Hans Patchy the Pirate Harold SquarePants Dirty Bubble Grandpa SquarePants Other miscellaneous characters Clancy Brown Mr. Krabs Other miscellaneous characters Rodger Bumpass Squidward Tentacles Other miscellaneous characters Bill Fagerbakke Patrick Star Other miscellaneous characters Mr. Lawrence Plankton Potty the Parrot Realistic Fish Head Larry the Lobster Other miscellaneous characters Jill Talley Karen Other miscellaneous characters Carolyn Lawrence Sandy Cheeks Other miscellaneous characters Mary Jo Catlett Mrs. Puff Other miscellaneous characters Lori Alan Pearl Other miscellaneous characters
  Fact 0.0: Tom Kenny voices SpongeBob SquarePants.
  Fact 0.1: Tom Kenny voices Gary the Snail, French Narrator, Hans, Patchy the Pirate, Harold SquarePants, Dirty Bubble, and Grandpa SquarePants.
  Fact 0.2: Tom Kenny is listed under other miscellaneous characters.
  Fact 0.3: Clancy Brown voices Mr. Krabs.
  Fact 0.4: Clancy Brown is listed under other miscellaneous characters.
  Fact 0.5: Rodger Bumpass voices Squidward Tentacles.
  Fact 0.6: Rodger Bumpass is listed under other miscellaneous characters.
  Fact 0.7: Bill Fagerbakke voices Patrick Star.
  Fact 0.8: Bill Fagerbakke is listed under other miscellaneous characters.
  Fact 0.9: Mr. Lawrence voices Plankton, Potty the Parrot, Realistic Fish Head, and Larry the Lobster.
  Fact 0.10: Mr. Lawrence is listed under other miscellaneous characters.
  Fact 0.11: Jill Talley voices Karen.
  Fact 0.12: Jill Talley is listed under other miscellaneous characters.
  Fact 0.13: Carolyn Lawrence voices Sandy Cheeks.
  Fact 0.14: Carolyn Lawrence is listed under other miscellaneous characters.
  Fact 0.15: Mary Jo Catlett voices Mrs. Puff.
  Fact 0.16: Mary Jo Catlett is listed under other miscellaneous characters.
  Fact 0.17: Lori Alan voices Pearl.
  Fact 0.18: Lori Alan is listed under other miscellaneous characters.
Sentence 1: There are more than 100 freshwater fish species, varying from the giant European catfish (in the Tagus International Natural Park) to some small and endemic species that live only in small lakes (along the western portion of country, for example). Some of these rare and specific species are highly endangered because of habitat loss, pollution and drought. Up-welling along the west coast of Portugal makes the sea extremely rich in nutrients and diverse species of marine fish; the Portuguese marine waters are one of the richest in the world. Marine fish species are more common, and include thousands of species, such as the sardine (Sardina pilchardus), tuna and Atlantic mackerel. Bioluminescent species are also well represented (including species in different colour spectrum and forms), like the glowing plankton that are possible to observe in some beaches.
  Fact 1.0: There are more than 100 freshwater fish species in Portugal.
  Fact 1.1: Portuguese freshwater fish species vary from the giant European catfish in the Tagus International Natural Park to small endemic species that live only in small lakes.
  Fact 1.2: The small endemic freshwater species live along the western portion of the country, for example.
  Fact 1.3: Some of these rare and specific freshwater species are highly endangered because of habitat loss, pollution and drought.
  Fact 1.4: Up-welling along the west coast of Portugal makes the sea extremely rich in nutrients and diverse species of marine fish.
  Fact 1.5: The Portuguese marine waters are one of the richest in the world.
  Fact 1.6: Marine fish species are more common and include thousands of species.
  Fact 1.7: Marine fish species include the sardine (Sardina pilchardus), tuna and Atlantic mackerel.
  Fact 1.8: Bioluminescent species are well represented in Portugal, including species in different colour spectrums and forms.
  Fact 1.9: Glowing plankton can be observed on some Portuguese beaches.

Retrieved items:
<item 1>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Matt Berry as the voice of Bubbles, a time - traveling dolphin Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as
the voice of Perch Perkins and other fish characters Nolan North as the voice of Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as
the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 1>

<item 2>
List of SpongeBob SquarePants cast members
Actor Character (s) Tom Kenny SpongeBob SquarePants Gary the Snail French Narrator Hans Patchy the Pirate Harold SquarePants Dirty Bubble Grandpa SquarePants
Other miscellaneous characters Clancy Brown Mr. Krabs Other miscellaneous characters Rodger Bumpass Squidward Tentacles Other miscellaneous characters Bill
Fagerbakke Patrick Star Other miscellaneous characters Mr. Lawrence Plankton Potty the Parrot Realistic Fish Head Larry the Lobster Other miscellaneous
characters Jill Talley Karen Other miscellaneous characters Carolyn Lawrence Sandy Cheeks Other miscellaneous characters Mary Jo Catlett Mrs. Puff Other
miscellaneous characters Lori Alan Pearl Other miscellaneous characters
</item 2>

<item 3>
Bill Fagerbakke
William Mark Fagerbakke (/ ˈfeɪɡərbɑːki /; born October 4, 1957) is an American actor and voice actor. He is best known for his long - running roles as Patrick
Star in the animated series SpongeBob SquarePants and Michael ``Dauber ''Dybinski on the sitcom Coach. He also appeared in 12 episodes of the sitcom How I Met
Your Mother as Marshall Eriksen's father Marvin.
</item 3>

<item 4>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Antonio Banderas as Burger Beard the Pirate Clancy Brown as the voice of
Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill
Fagerbakke as the voice of Patrick Star / Mr. Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr.
Krabs' arch - rival and Karen's husband Jill Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy
Cheeks / The Rodent, a squirrel from Texas Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs,
a teenage whale who is Mr.
</item 4>

<item 5>
SpongeBob SquarePants (season 1)
The first season of the American animated television sitcom SpongeBob SquarePants, created by former marine biologist and animator Stephen Hillenburg, aired
from May 1, 1999 to April 8, 2000, and consists of 20 episodes. The series chronicles the exploits and adventures of the title character and his various friends
in the fictional underwater city of Bikini Bottom. The show features the voices of Tom Kenny, Bill Fagerbakke, Rodger Bumpass, Clancy Brown, Mr. Lawrence, Jill
Talley, Carolyn Lawrence, Mary Jo Catlett, and Lori Alan. Among the first guest stars to appear on the show were Ernest Borgnine and Tim Conway voicing the
superhero characters of Mermaid Man and Barnacle Boy, respectively.
</item 5>

<item 6>
The SpongeBob Movie: Sponge Out of Water
The SpongeBob Movie: Sponge Out of Water is a 2015 American 3D live-action/animated absurdist comedy film based on the animated television series "SpongeBob
SquarePants". A stand-alone sequel to "The SpongeBob SquarePants Movie" (2004), it was directed by former series showrunner Paul Tibbitt in his directorial
debut, with live-action sequences directed by Mike Mitchell. It was the first film to be produced by Paramount Animation and the second film in the "SpongeBob
SquarePants" film series. The film stars Antonio Banderas and features the show's regular voice cast, who returned to reprise their respective roles from the
series and the previous film. The plot follows a pirate named Burger Beard, who steals the Krabby Patty secret formula using a magical book that makes any text
written upon it come true. SpongeBob and his friends must travel to the surface to confront Burger Beard and get the formula back.
</item 6>

<item 7>
SpongeBob SquarePants (season 1)
The first season of the American animated television sitcom SpongeBob SquarePants, created by former marine biologist and animator Stephen Hillenburg, aired on
Nickelodeon from May 1, 1999 to April 8, 2000, and consists of 20 episodes. The series chronicles the exploits and adventures of the title character and his
various friends in the fictional underwater city of Bikini Bottom. The show features the voices of Tom Kenny, Bill Fagerbakke, Rodger Bumpass, Clancy Brown, Mr.
Lawrence, Jill Talley, Carolyn Lawrence, Mary Jo Catlett, and Lori Alan. Among the first guest stars to appear on the show were Ernest Borgnine and Tim Conway
voicing the superhero characters of Mermaid Man and Barnacle Boy, respectively.
</item 7>

<item 8>
Mr. Lawrence
Douglas Lawrence Osowski, credited as Mr. Lawrence and sometimes Doug Lawrence, is an American voice actor, writer, director, comedian, and storyboard artist.
He is known for his work as a writer and actor for the animated series Rocko's Modern Life and SpongeBob SquarePants.
</item 8>

<item 9>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Clancy Brown as the voice of Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and
Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill Fagerbakke as the voice of Patrick Star / Mr.
Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr. Krabs' arch - rival and Karen's husband Jill
Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy Cheeks / The Rodent, a squirrel from Texas
Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs, a teenage whale who is Mr.
</item 9>

<item 10>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Antonio Banderas as Burger Beard, the pirate who stole the Krabby Patty formula Matt Berry as the voice of Bubbles, a time - traveling dolphin
Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as the voice of Perch Perkins and other fish characters Nolan North as the voice of
Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 10>
=== END ITEM id=5cd124e0b24b98f6 ===
