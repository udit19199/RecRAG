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

=== ITEM id=4c14c015382156a6 ===
Gold sentences and facts:
Sentence 0: Riverside Plaza is a modernist and brutalist apartment complex designed by Ralph Rapson that opened in Minneapolis, Minnesota in 1973. Situated on the edge of downtown Minneapolis in the Cedar-Riverside neighborhood, and next to both the University of Minnesota's West Bank and Augsburg University, the site contains the 39-story McKnight Building, the tallest structure outside of the city's central business district. Initially known as Cedar Square West, exterior shots of the complex were featured on television as the residence of Mary Richards in sixth and seventh seasons of "The Mary Tyler Moore Show".
  Fact 0.0: Riverside Plaza is a modernist and brutalist apartment complex designed by Ralph Rapson.
  Fact 0.1: Riverside Plaza opened in Minneapolis, Minnesota in 1973.
  Fact 0.2: Riverside Plaza is situated on the edge of downtown Minneapolis in the Cedar-Riverside neighborhood.
  Fact 0.3: Riverside Plaza is next to both the University of Minnesota's West Bank and Augsburg University.
  Fact 0.4: The Riverside Plaza site contains the 39-story McKnight Building.
  Fact 0.5: The McKnight Building is the tallest structure outside of the city's central business district.
  Fact 0.6: Riverside Plaza was initially known as Cedar Square West.
  Fact 0.7: Exterior shots of Riverside Plaza were featured on television as the residence of Mary Richards in the sixth and seventh seasons of 'The Mary Tyler Moore Show'.
Sentence 1: Southeast Library's building was designed by master architect Ralph Rapson and originally functioned as a credit union for university and state employees. It opened as a library in 1967. The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December 29, 1966. It opened as the new Southeast Library on December 26, 1967.
  Fact 1.0: Southeast Library's building was designed by master architect Ralph Rapson.
  Fact 1.1: The Southeast Library building originally functioned as a credit union for university and state employees.
  Fact 1.2: The Southeast Library opened as a library in 1967.
  Fact 1.3: The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December 29, 1966.
  Fact 1.4: The State Capitol Credit Union building at 1222 Fourth Street Southeast opened as the new Southeast Library on December 26, 1967.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the river's confluence with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 2.3: The city is abundantly rich in water, with 13 lakes.
  Fact 2.4: The city has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.5: The city's water features are many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 2.6: Minneapolis was once the world's flour milling capital.
  Fact 2.7: Minneapolis was a hub for timber.
  Fact 2.8: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 2.9: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.10: As of the same period, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.11: Minneapolis is an integral link to the global economy.
  Fact 2.12: Minneapolis is categorized as a global city.
Sentence 3: In the Treaty of Paris after the Revolution, the British had ceded the lands between the Appalachian Mountains and the Mississippi River to the United States, without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there. Because many of the tribes had fought as allies of the British, the United States compelled tribal leaders to sign away lands in postwar treaties, and began dividing these lands for settlement. This provoked a war in the Northwest Territory in which the U.S. forces performed poorly; the Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at the hands of American Indians. President Washington dispatched a newly trained army to the region, which decisively defeated the Indian confederacy at the Battle of Fallen Timbers in 1794.
  Fact 3.0: The British had ceded the lands between the Appalachian Mountains and the Mississippi River to the United States in the Treaty of Paris after the Revolution.
  Fact 3.1: The British ceded these lands without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there.
  Fact 3.2: Many of the tribes had fought as allies of the British.
  Fact 3.3: The United States compelled tribal leaders to sign away lands in postwar treaties.
  Fact 3.4: The United States began dividing these lands for settlement.
  Fact 3.5: This provoked a war in the Northwest Territory in which the U.S. forces performed poorly.
  Fact 3.6: The Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at the hands of American Indians.
  Fact 3.7: President Washington dispatched a newly trained army to the region.
  Fact 3.8: The newly trained army decisively defeated the Indian confederacy at the Battle of Fallen Timbers in 1794.

Retrieved items:
<item 1>
Geography of the United States
The United States shares land borders with Canada (to the north) and Mexico (to the south), and a territorial water border with Russia in the northwest, and two
territorial water borders in the southeast between Florida and Cuba, and Florida and the Bahamas. The contiguous forty-eight states are otherwise bounded by the
Pacific Ocean on the west, the Atlantic Ocean on the east, and the Gulf of Mexico to the southeast. Alaska borders the Pacific Ocean to the south, the Bering
Strait to the west, and the Arctic Ocean to the north, while Hawaii lies far to the southwest of the mainland in the Pacific Ocean.
</item 1>

<item 2>
Strasbourg
The Bibliothèque nationale et universitaire (BNU) is, with its collection of more than 3,000,000 titles, the second largest library in France after the
Bibliothèque nationale de France. It was founded by the German administration after the complete destruction of the previous municipal library in 1871 and holds
the unique status of being simultaneously a students' and a national library. The Strasbourg municipal library had been marked erroneously as "City Hall" in a
French commercial map, which had been captured and used by the German artillery to lay their guns. A librarian from Munich later pointed out "...that the
destruction of the precious collection was not the fault of a German artillery officer, who used the French map, but of the slovenly and inaccurate scholarship
of a Frenchman."
</item 2>

<item 3>
Grand Army of the Republic Hall (Johnstown, Pennsylvania)
Grand Army of the Republic Hall is a historic clubhouse building located at Johnstown, Cambria County, Pennsylvania. It was built in 1893, and is a three-story
brick building with a flat roof, three bays by seven bays. The front facade features two carved stone insets with a cannon and crossed sword motif. It was built
by the local chapter of the Grand Army of the Republic and later converted to offices. The building was damaged in the Flood of 1977.
</item 3>

<item 4>
Lake Superior
Lake Superior is the largest of the Great Lakes of North America. The lake is shared by the Canadian province of Ontario to the north, the US state of Minnesota
to the west, and Wisconsin and the Upper Peninsula of Michigan to the south. It is generally considered the largest freshwater lake in the world by surface
area. It is the world's third - largest freshwater lake by volume and the largest by volume in North America. The furthest north and west of the Great Lakes
chain, Superior has the highest elevation and drains into the St. Mary's River.
</item 4>

<item 5>
Military history of the United States
In the Treaty of Paris after the Revolution, the British had ceded the lands between the Appalachian Mountains and the Mississippi River to the United States,
without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there. Because many of the tribes had fought as allies of the British, the
United States compelled tribal leaders to sign away lands in postwar treaties, and began dividing these lands for settlement. This provoked a war in the
Northwest Territory in which the U.S. forces performed poorly; the Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at
the hands of American Indians. President Washington dispatched a newly trained army to the region, which decisively defeated the Indian confederacy at the
Battle of Fallen Timbers in 1794.
</item 5>

<item 6>
Two Mile Square Reservation
The Two Mile Square Reservation or Two Mile Square Reserve was a tract of land in Ohio ceded by Native Americans to the United States of America in the Treaty
of Greenville in 1795. It was subsequently surveyed in a manner different from surrounding land, and lots sold to settlers.
</item 6>

<item 7>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 7>

<item 8>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 8>

<item 9>
General William C. Westmoreland Bridge
The General William C. Westmoreland Bridge connects the city of North Charleston with the West Ashley area of Charleston in South Carolina. Composed of twin
spans, it carries two lanes of Interstate 526 in each direction across the Ashley River and the surrounding marshes. It is often referred to as simply the
"Westmoreland Bridge".
</item 9>

<item 10>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 10>

<item 11>
Ducharme Bridge
The Ducharme Bridge (French: "Pont Ducharme") is a covered bridge with a lattice truss structure, which crosses the Bostonnais River in the center of La
Bostonnais, Quebec. The bridge was built in 1946 and it is long. It was classified as a historic monument in 2006, because it was a late example of an
elaborated town bridge, a truss developed by the Departement of colonization of Quebec at the turn of the 20th century. It was named after Romulus Ducharme, MLA
of Laviolette in 1936-1939 and 1944-1966.
</item 11>

<item 12>
Fort Delaware State Park
Fort Delaware State Park is a Delaware state park on Pea Patch Island in New Castle County, Delaware, in the United States. A fortress was built on Pea Patch
Island by the United States Army in 1815, near the conclusion of the War of 1812, to protect the harbors of Wilmington, Delaware and Philadelphia, Pennsylvania.
The fort was burned and rebuilt in the years prior to the American Civil War, and soon after the start of the war the fort was converted to a Prisoner of War
camp. Fort Delaware continued to protect the mouth of the Delaware River through World War I and II. Pea Patch Island and Fort Delaware was declared surplus
land by the United States Department of Defense in 1945.
</item 12>

<item 13>
Admission to the Union
The Admission to the Union Clause of the United States Constitution, oftentimes called the New States Clause, and found at Article IV, Section 3, Clause 1,
authorizes the Congress to admit new states into the United States beyond the thirteen already in existence at the time the Constitution went into effect.
</item 13>

<item 14>
Washington (state)
Washington (/ ˈwɒʃɪŋtən / (listen)) is a state in the Pacific Northwest region of the United States. Named after George Washington, the first President of the
United States, the state was made out of the western part of the Washington Territory, which had been ceded by Britain in 1846 in accordance with the Oregon
Treaty in the settlement of the Oregon boundary dispute. It was admitted to the Union as the 42nd state in 1889. Olympia is the state capital. Washington is
sometimes referred to as Washington State or the State of Washington to distinguish it from Washington, D.C., the capital of the U.S., which is often shortened
to Washington.
</item 14>

<item 15>
Central Library (Kansas City, Missouri)
The Central Library is the main library of the Kansas City Public Library system, which is located in the Library District of Downtown Kansas City, Missouri,
United States. It is situated at 14 West 10th Street, at the corner of West 10th Street and Baltimore Avenue, across Baltimore Avenue from the Kansas City Club
and up from the New York Life Building. It contains the administration of Kansas City's library system.
</item 15>

<item 16>
American Civil War
Eight remaining slave states continued to reject calls for secession. Outgoing Democratic President James Buchanan and the incoming Republicans rejected
secession as illegal. Lincoln's March 4, 1861, inaugural address declared that his administration would not initiate a civil war. Speaking directly to the
``Southern States '', he attempted to calm their fears of any threats to slavery, reaffirming,`` I have no purpose, directly or indirectly to interfere with the
institution of slavery in the United States where it exists. I believe I have no lawful right to do so, and I have no inclination to do so.'' After Confederate
forces seized numerous federal forts within territory claimed by the Confederacy, efforts at compromise failed and both sides prepared for war. The Confederates
assumed that European countries were so dependent on ``King Cotton ''that they would intervene, but none did, and none recognized the new Confederate States of
America.
</item 16>

<item 17>
Imperialism
One key figure in the plans for what would come to be known as American Empire, was a geographer named Isiah Bowman. Bowman was the director of the American
Geographical Society in 1914. Three years later in 1917, he was appointed to then President Woodrow Wilson's inquiry in 1917. The inquiry was the idea of
President Wilson and the American delegation from the Paris Peace Conference. The point of this inquiry was to build a premise that would allow for U.S
authorship of a 'new world' which was to be characterized by geographical order. As a result of his role in the inquiry, Isiah Bowman would come to be known as
Wilson's geographer.
</item 17>

<item 18>
John F. Thorson
The United States Army ship which served in the Pacific Ocean at the end of World War II was named in his honor.
</item 18>

<item 19>
Bridge of the Gods (land bridge)
The Bridge of the Gods was a natural dam created by the Bonneville Slide, a major landslide that dammed the Columbia River near present-day Cascade Locks,
Oregon in the Pacific Northwest of the United States. The river eventually breached the bridge and washed much of it away, but the event is remembered in local
legends of the Native Americans as the "Bridge of the Gods".
</item 19>

<item 20>
Louisiana Purchase
The Kingdom of France controlled the Louisiana territory from 1699 until it was ceded to Spain in 1762. In 1800, Napoleon, then the First Consul of the French
Republic, hoping to re-establish an empire in North America, regained ownership of Louisiana. However, France's failure to put down the revolt in Saint -
Domingue, coupled with the prospect of renewed warfare with the United Kingdom, prompted Napoleon to sell Louisiana to the United States to fund his military.
The Americans originally sought to purchase only the port city of New Orleans and its adjacent coastal lands, but quickly accepted the bargain. The Louisiana
Purchase occurred during the term of the third President of the United States, Thomas Jefferson. Before the purchase was finalized, the decision faced
Federalist Party opposition; they argued that it was unconstitutional to acquire any territory. Jefferson agreed that the U.S. Constitution did not contain
explicit provisions for acquiring territory, but he asserted that his constitutional power to negotiate treaties was sufficient.
</item 20>

<item 21>
Lake Michigan–Huron
Lake Michigan -- Huron (also Huron -- Michigan) is the combined waters of Lake Michigan and Lake Huron, which are joined through the 5 - mile (8.0 km) wide, 20
- fathom (120 ft; 37 m) deep, open - water Straits of Mackinac. Huron and Michigan are hydrologically a single lake because the flow of water through the
straits keeps their water levels in near - equilibrium. (Although the flow is generally eastward, the water moves in either direction depending on local
conditions.) Combined, Lake Michigan -- Huron is the largest fresh water lake by area in the world. If Lake Huron and Lake Michigan are considered two separate
lakes, Lake Superior is larger than either.
</item 21>

<item 22>
Territorial evolution of the United States
Regarding internal borders, while territories could shift wildly in size, once established a state has commonly remained within its borders, barring small
changes due to river shifts. Only four states -- Maine, Kentucky, Vermont, and West Virginia -- have been created from land claimed by another state; all of the
others were created from territories or directly from acquisitions. The last state of the contiguous United States, commonly called the ``lower 48, ''was
admitted in 1912; the fiftieth and most recent state was admitted in 1959.
</item 22>

<item 23>
Treaty
In the United States, the term "treaty" has a different, more restricted legal sense than exists in international law. United States law distinguishes what it
calls treaties from executive agreement, congressional-executive agreements, and sole executive agreements. All four classes are equally treaties under
international law; they are distinct only from the perspective of internal American law. The distinctions are primarily concerning their method of approval.
Whereas treaties require advice and consent by two-thirds of the Senators present, sole executive agreements may be executed by the President acting alone. Some
treaties grant the President the authority to fill in the gaps with executive agreements, rather than additional treaties or protocols. And finally,
congressional-executive agreements require majority approval by both the House and the Senate, either before or after the treaty is signed by the President.
</item 23>

<item 24>
Tennessee
The state of Tennessee is rooted in the Watauga Association, a 1772 frontier pact generally regarded as the first constitutional government west of the
Appalachians. What is now Tennessee was initially part of North Carolina, and later part of the Southwest Territory. Tennessee was admitted to the Union as the
16th state on June 1, 1796. Tennessee was the last state to leave the Union and join the Confederacy at the outbreak of the U.S. Civil War in 1861. Occupied by
Union forces from 1862, it was the first state to be readmitted to the Union at the end of the war.
</item 24>

<item 25>
Grant Park, Atlanta
Grant Park was established in 1883 when Lemuel P. Grant, a successful engineer and businessman, gave the city of Atlanta 100 acres (40 ha) in the newly
developed ``suburb ''where he lived. In 1890, the city acquired another 44 acres (18 ha) for the park and appointed its first park commissioner, Sidney Root. In
1903, the Olmsted Brothers (sons of Frederick Law Olmsted) were hired to create a plan for the park. The original park included a lake, named Lake Abana, to
handle storm - water runoff.
</item 25>

<item 26>
New York City
At the end of the Second Anglo-Dutch War, the English gained New Amsterdam (New York) in North America in exchange for Dutch control of Run, an Indonesian
island. Several intertribal wars among the Native Americans and some epidemics brought on by contact with the Europeans caused sizable population losses for the
Lenape between the years 1660 and 1670. By 1700, the Lenape population had diminished to 200.
</item 26>

<item 27>
DeSoto Bridge
After the collapse of the I-35W Mississippi River bridge in Minneapolis on August 1, 2007, Minnesota Governor Tim Pawlenty ordered the DeSoto Bridge and two
other bridges in Minnesota to be inspected. The three bridges have a design similar to that of the former I-35W bridge.
</item 27>

<item 28>
Fire and Water (sculpture)
Fire and Water is a public art work by American artist John Luttropp, located on the southwest side of Milwaukee, Wisconsin. The multi-element architectural
sculpture was created for the entrance of the Milwaukee Fire Department Engine Company #25 station. It is located at 300 S. 84th St.
</item 28>

<item 29>
Thomas Tudor Tucker
Thomas Tudor Tucker (June 25, 1745 – May 2, 1828) was a Bermuda-born American physician and politician representing Charleston, South Carolina. He was elected
from South Carolina in both the Continental Congress and the U.S. House. He later was appointed as Treasurer of the United States and served from 1801 to his
death in 1828, establishing a record as the longest-serving Treasurer.
</item 29>

<item 30>
History of Singapore
On 7 June 1823, John Crawfurd signed a second treaty with the Sultan and Temenggong, which extended British possession to most of the island. The Sultan and
Temenggong traded most of their administrative rights of the island, including the collection of port taxes for lifelong monthly payments of $1500 and $800
respectively. This agreement brought the island under the British Law, with the provision that it would take into account Malay customs, traditions and
religion. Raffles replaced Farquhar with John Crawfurd, an efficient and frugal administrator, as the new governor. In October 1823, Raffles departed for
Britain and would never return to Singapore as he died in 1826, at the age of 44. In 1824, Singapore was ceded in perpetuity to the East India Company by the
Sultan.
</item 30>

<item 31>
Hod Lisenbee
Lisenbee was born on September 23, 1898, in Clarksville, Tennessee, to John M. Lisenbee and Sarah Adiline Lisenbee, both of Clarksville, the second of six
children. He attended Southwestern Presbyterian University, now Austin Peay State University in Clarksville, Tennessee, and he was married to Ms. Carrie West, a
nurse graduate student. Together they had two daughters.
</item 31>

<item 32>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 32>

<item 33>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 33>

<item 34>
Elliott Bay
Elliott Bay is a part of the Central Basin region of Puget Sound in the U.S. state of Washington that extends southeastward between West Point in the north and
Alki Point in the south. Seattle was founded on this body of water in the 1850s and has since grown to encompass it completely. The waterway it provides to the
Pacific Ocean has served as a key element of the city's economy, enabling the Port of Seattle to become one of the busiest ports in the United States.
</item 34>

<item 35>
Louisiana Purchase
A dispute soon arose between Spain and the United States regarding the extent of Louisiana. The territory's boundaries had not been defined in the 1762 Treaty
of Fontainebleau that ceded it from France to Spain, nor in the 1801 Third Treaty of San Ildefonso ceding it back to France, nor the 1803 Louisiana Purchase
agreement ceding it to the United States.
</item 35>

<item 36>
Lewis A. Grant
Lewis Addison Grant (January 17, 1828 – March 20, 1918) was a teacher, lawyer, soldier in the Union Army during the American Civil War, and later United States
Assistant Secretary of War. He was among the leading officers from the state of Vermont, and received the Medal of Honor for "personal gallantry and
intrepidity."
</item 36>

<item 37>
Territorial waters
Territorial waters or a territorial sea, as defined by the 1982 United Nations Convention on the Law of the Sea, is a belt of coastal waters extending at most
12 nautical miles (22.2 km; 13.8 mi) from the baseline (usually the mean low - water mark) of a coastal state. The territorial sea is regarded as the sovereign
territory of the state, although foreign ships (civilian) are allowed innocent passage through it, or transit passage for straits; this sovereignty also extends
to the airspace over and seabed below. Adjustment of these boundaries is called, in international law, maritime delimitation.
</item 37>

<item 38>
Panama Canal Zone
Roosevelt was angered by the Colombians' actions, especially when the Colombian Senate made a counteroffer that was more financially advantageous to Colombia. A
Frenchman who had worked on his nation's canal efforts, Philippe Bunau - Varilla, represented Panamanian insurgents; he met with Roosevelt and with Secretary of
State John Hay, who saw to it that his principals received covert support. When the revolution came in November 1903, the United States intervened to protect
the rebels, who succeeded in taking over the province, declaring it independent as the Republic of Panama. Bunau - Varilla was initially the Panamanian
representative in the United States, though he was about to be displaced by actual Panamanians, and hastily negotiated a treaty, giving the United States a zone
20 miles (32 km) wide and full authority to pass laws to govern that zone. The Panama Canal Zone (Canal Zone, or Zone) excluded Panama City and Colón, but
included four offshore islands, and permitted the United States to add to the zone any additional lands needed to carry on canal operations.
</item 38>

<item 39>
Oklahoma City
The city is roughly bisected by the North Canadian River (recently renamed the Oklahoma River inside city limits). The North Canadian once had sufficient flow
to flood every year, wreaking destruction on surrounding areas, including the central business district and the original Oklahoma City Zoo. In the 1940s, a dam
was built on the river to manage the flood control and reduced its level. In the 1990s, as part of the citywide revitalization project known as MAPS, the city
built a series of low-water dams, returning water to the portion of the river flowing near downtown. The city has three large lakes: Lake Hefner and Lake
Overholser, in the northwestern quarter of the city; and the largest, Lake Stanley Draper, in the sparsely populated far southeast portion of the city.
</item 39>

<item 40>
Mexican Cession
The Mexican Cession of 1848 is a historical name in the United States for the region of the modern day southwestern United States that Mexico ceded to the U.S.
in the Treaty of Guadalupe Hidalgo in 1848. It had not been part of the areas east of the Rio Grande which had been claimed by the Republic of Texas, though the
Texas annexation resolution two years earlier had not specified the southern and western boundary of Texas. The Mexican Cession (529,000 sq. miles) was the
third largest acquisition of territory in US history. The largest was the Louisiana Purchase, with some 827,000 sq. miles, followed by the acquisition of Alaska
(about 586,000 sq. miles).
</item 40>

<item 41>
American Indian Wars
When the British made peace with the Americans in the Treaty of Paris (1783), they ceded a vast amount of Native American territory (without the consent of the
indigenous peoples) to the United States. The United States treated the Native Americans who had fought with the British as enemy allies, a conquered people who
had lost their land. The federal government of the United States was eager to expand, and the national government did so by purchasing Native American land in
treaties and through warfare.
</item 41>

<item 42>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 42>

<item 43>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 43>

<item 44>
Dwight D. Eisenhower
That evening, Eisenhower's body was placed onto a train en route to Abilene, Kansas, the last time a funeral train has been used as part of funeral proceedings
of an American president. His body arrived on April 2, and was interred later that day in a small chapel on the grounds of the Eisenhower Presidential Library.
The president's body was buried as a General of the Army. The family used an $80 standard soldier's casket, and dressed Eisenhower's body in his famous short
green jacket. His only medals worn were: the Army Distinguished Service Medal with three oak leaf clusters, the Navy Distinguished Service Medal, and the Legion
of Merit. Eisenhower is buried alongside his son Doud, who died at age 3 in 1921. His wife Mamie was buried next to him after her death in 1979.
</item 44>

<item 45>
Antietam Avenue Bridge
The Antietam Avenue Bridge was located where Antietam Avenue passed over the Dequindre Cut (formerly owned by the Grand Trunk Western Railroad) in Detroit,
Michigan. It has been demolished due to structural deficiencies and will be reconstructed. The original bridge was listed on the National Register of Historic
Places in 2000.
</item 45>

<item 46>
Aurora Bridge
The Aurora Bridge (officially called the George Washington Memorial Bridge) is a cantilever and truss bridge that carries State Route 99 (Aurora Avenue North)
over the west end of Seattle's Lake Union and connects Queen Anne and Fremont. The bridge is located just east of the Fremont Cut, which itself is spanned by
the Fremont Bridge.
</item 46>

<item 47>
Frank T. and Polly Lewis House
The Frank T. and Polly Lewis House is located in Lodi, Wisconsin, United States. It was added to the National Register of Historic Places in 2009. The house is
located within the Portage Street Historic District.
</item 47>

<item 48>
Virginia
Virginia has a total area of , including of water, making it the 35th-largest state by area. Virginia is bordered by Maryland and Washington, D.C. to the north
and east; by the Atlantic Ocean to the east; by North Carolina to the south; by Tennessee to the southwest; by Kentucky to the west; and by West Virginia to the
north and west. Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River. The southern
border is defined as the 36° 30′ parallel north, though surveyor error led to deviations of as much as three arcminutes. The border with Tennessee was not
settled until 1893, when their dispute was brought to the U.S. Supreme Court.
</item 48>

<item 49>
Atlantic City, New Jersey
By 1878, because of the growing popularity of the city, one railroad line could no longer keep up with demand. Soon, the Philadelphia and Atlantic City Railway
was also constructed to transport tourists to Atlantic City. At this point massive hotels like The United States and Surf House, as well as smaller rooming
houses, had sprung up all over town. The United States Hotel took up a full city block between Atlantic, Pacific, Delaware, and Maryland Avenues. These hotels
were not only impressive in size, but featured the most updated amenities, and were considered quite luxurious for their time.
</item 49>

<item 50>
Kent Free Library
During the 2004–06 expansion, the three previous additions to the original Carnegie library were demolished and a new three-story addition was built in their
places while the original Carnegie library was renovated and restored. The addition tripled available space to approximately . During construction, the library
was housed in Kent's University Plaza shopping center. The current building and the renovated Carnegie portion opened on September 26, 2006, 103 years after the
Carnegie library first opened.
</item 50>

<item 51>
Jefferson Memorial Forest
The Jefferson Memorial Forest is a forest located in southwest Louisville, Kentucky, in the Knobs region of Kentucky. At , it is the largest municipal urban
forest in the United States.
</item 51>

<item 52>
Selway National Forest
Selway National Forest was established by the U.S. Forest Service in Idaho on July 1, 1911 with from parts of Clearwater National Forest and Nez Perce National
Forest. On October 29, 1934 the entire forest was divided between Bitterroot, Clearwater, Lolo and Nez Perce, and the name was discontinued.
</item 52>

<item 53>
Jennings Randolph Bridge
The Jennings Randolph Bridge, built in 1977, is the largest Pratt truss bridge in North America. It spans over the Ohio River between Chester, West Virginia and
East Liverpool, Ohio. The bridge is located on U.S. Route 30 and is named after U.S. Senator Jennings Randolph (D-WV). It replaced the 1897 Chester Bridge.
</item 53>

<item 54>
Constitution Gardens
Constitution Gardens is a park area in Washington, D.C., United States, located within the boundaries of the National Mall. The park is bounded on the west by
the Vietnam Veterans Memorial, on the east by 17th St NW, on the north by Constitution Avenue, and on the south by the Reflecting Pool. Constitution Gardens has
a small pond, which contains an island open to pedestrians.
</item 54>

<item 55>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 55>

<item 56>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 56>

<item 57>
John Trumbull Birthplace
The John Trumbull Birthplace, also known as the Governor Jonathan Trumbull House, is a historic house museum on the Lebanon Green in Lebanon, Connecticut. Built
in 1735 by Joseph Trumbull as a wedding present for his son Jonathan (1710-1785), the house was a center of political and military strategy during the American
Revolutionary War, when Jonathan Trumbull was Governor of Connecticut. It was also the birthplace of John Trumbull (1756-1843), an artist known for his
depictions of the war and its people. The house was designated a National Historic Landmark in 1965.
</item 57>

<item 58>
35 East Wacker
35 East Wacker, also known as the Jewelers' Building, is a 40-story historic building in the Loop community area of Chicago, Illinois, United States, located at
the intersections of Wabash Avenue, and facing the Chicago River. It was built from 1925 to 1927, and was co-designed by Joachim G. Giaver and Frederick P.
Dinkelberg. It was once considered to be the tallest building in the world outside New York City. Formerly the Pure Oil Building and North American Life
Insurance Building, 35 East Wacker was listed in 1978 as a contributing property to the Michigan–Wacker Historic District on the National Register of Historic
Places, and was designated a Chicago Landmark on February 9, 1994.
</item 58>

<item 59>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 59>

<item 60>
Marquette–Joliet Bridge
The Marquette–Joliet Bridge is a bridge crossing the Mississippi River, connecting Marquette, Iowa and Prairie du Chien, Wisconsin. Local residents refer to the
bridge as the Prairie Bridge or the Marquette Bridge; both terms are used equally.
</item 60>

<item 61>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 61>

<item 62>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 62>

<item 63>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is long, and its largest tributary is the Snake River. Its drainage basin is roughly the size of France and extends
into seven US states and a Canadian province. The fourth-largest river in the United States by volume, the Columbia has the greatest flow of any North American
river entering the Pacific.
</item 63>

<item 64>
Founding Fathers of the United States
The newly founded country of the United States had to create a new government to replace the British Parliament. The U.S. adopted the Articles of Confederation,
a declaration that established a national government with a one - house legislature. Its ratification by all thirteen colonies gave the second Congress a new
name: the Congress of the Confederation, which met from 1781 to 1789. The Constitutional Convention took place during the summer of 1787, in Philadelphia.
Although the Convention was called to revise the Articles of Confederation, the intention from the outset for some including James Madison and Alexander
Hamilton was to create a new frame of government rather than amending the existing one. The delegates elected George Washington to preside over the Convention.
The result of the Convention was the United States Constitution and the replacement of the Continental Congress with the United States Congress.
</item 64>

<item 65>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 65>

<item 66>
Edward Burleson
Edward Burleson (December 15, 1798 – December 26, 1851) was the third Vice President of the Republic of Texas. After Texas was annexed to the United States, he
served in the State Senate. Prior to his government service in Texas, he was a commander of Texian Army forces during the Texas Revolution. Before moving to
Texas, he served in militias in Alabama, Missouri, and Tennessee, and fought in the War of 1812. Burleson was the soldier that was given Santa Anna's sword when
he surrendered.
</item 66>

<item 67>
10th Avenue Bridge
The 10th Avenue Bridge crosses the Mississippi River near downtown Minneapolis, Minnesota and also in proximity to the University of Minnesota. The bridge was
formerly called the Cedar Avenue Bridge from days prior to the construction of the I-35W bridge when it connected to Cedar Ave. The bridge connects 10th Avenue
Southeast, on the east side of the Mississippi River to 19th Avenue South, on the west side. The bridge is considered the crowning achievement of Minneapolis
city engineer Kristoffer Olsen Oustad, who was one of four prominent Norwegian-American men who designed major structures in the region. It was added to the
National Register of Historic Places in 1989, and also marks the downstream boundary of the Saint Anthony Falls Historic District. During the days immediately
following the I-35W bridge collapse, the 10th Avenue Bridge was closed to traffic, then later reopened; it was one of the most used locations from which to view
the wreckage and the recovery efforts.
</item 67>

<item 68>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 68>

<item 69>
Tennessee
Tennessee was admitted to the Union on June 1, 1796 as the 16th state. It was the first state created from territory under the jurisdiction of the United States
federal government. Apart from the former Thirteen Colonies only Vermont and Kentucky predate Tennessee's statehood, and neither was ever a federal territory.
The state boundaries, according to the Constitution of the State of Tennessee, Article I, Section 31, stated that the beginning point for identifying the
boundary was the extreme height of the Stone Mountain, at the place where the line of Virginia intersects it, and basically ran the extreme heights of mountain
chains through the Appalachian Mountains separating North Carolina from Tennessee past the Indian towns of Cowee and Old Chota, thence along the main ridge of
the said mountain (Unicoi Mountain) to the southern boundary of the state; all the territory, lands and waters lying west of said line are included in the
boundaries and limits of the newly formed state of Tennessee. Part of the provision also stated that the limits and jurisdiction of the state would include
future land acquisition, referencing possible land trade with other states, or the acquisition of territory from west of the Mississippi River.
</item 69>

<item 70>
Panama Canal Zone
The Panamanians were minded to disavow the treaty, but Bunau - Varilla told the new government that if Panama did not agree, the United States would withdraw
its protection and make the best terms it could with Colombia. The Panamanians agreed, even adding a provision to the new constitution, at US request, allowing
the larger nation to intervene to preserve public order.
</item 70>

<item 71>
Missouri
Missouri is landlocked and borders eight different states as does its neighbor, Tennessee. No state in the U.S. touches more than eight. Missouri is bounded by
Iowa on the north; by Illinois, Kentucky, and Tennessee across the Mississippi River on the east; on the south by Arkansas; and by Oklahoma, Kansas, and
Nebraska (the last across the Missouri River) on the west. Whereas the northern and southern boundaries are straight lines, the Missouri Bootheel protrudes
southerly into Arkansas. The two largest rivers are the Mississippi (which defines the eastern boundary of the state) and the Missouri River (which flows from
west to east through the state) essentially connecting the two largest metros of Kansas City and St. Louis.
</item 71>

<item 72>
United States Bill of Rights
United States Bill of Rights United States Bill of Rights Created September 25, 1789 Ratified December 15, 1791 Location National Archives Author (s) James
Madison
</item 72>

<item 73>
Military history of the United States
Sectional tensions had long existed between the states located north of the Mason–Dixon line and those south of it, primarily centered on the "peculiar
institution" of slavery and the ability of states to overrule the decisions of the national government. During the 1840s and 1850s, conflicts between the two
sides became progressively more violent. After the election of Abraham Lincoln in 1860 (who southerners thought would work to end slavery) states in the South
seceded from the United States, beginning with South Carolina in late 1860. On April 12, 1861, forces of the South (known as the Confederate States of America
or simply the Confederacy) opened fire on Fort Sumter, whose garrison was loyal to the Union.
</item 73>

<item 74>
Walter P. Reuther Library
The Walter P. Reuther Library, Archives of Labor and Urban Affairs, located on the campus of Wayne State University in Detroit, Michigan, contains millions of
primary source documents related to the labor history of the United States, urban affairs, and the Wayne State University Archives. The building is named for
UAW President and Congress of Industrial Organizations President Walter Reuther.
</item 74>

<item 75>
Territorial evolution of the United States
Regarding internal borders, while territories could shift wildly in size, once established a state has commonly remained within its borders, barring small
changes due to river shifts. Only four states - Maine, Kentucky, Vermont, and West Virginia - have been created from land claimed by another state; all of the
others were created from territories or directly from acquisitions. The last state of the contiguous United States, commonly called the ``lower 48, ''was
admitted in 1912; the fiftieth and most recent state was admitted in 1959.
</item 75>

<item 76>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is 1,243 miles (2,000 km) long, and its largest tributary is the Snake River. Its drainage basin is roughly the size
of France and extends into seven US states and a Canadian province. The fourth - largest river in the United States by volume, the Columbia has the greatest
flow of any North American river entering the Pacific.
</item 76>

<item 77>
Edward Bates
Edward Bates served in the War of 1812 before moving to St. Louis, Missouri Territory, in 1814 with his older brother James, who started working as an attorney.
Their eldest brother Frederick Bates was already in St. Louis by that time, where he had served as Secretary of the Louisiana Territory and Secretary of the
Missouri Territory.
</item 77>

<item 78>
Edwin Lutyens
Sir Edwin Landseer Lutyens, (; ; 29 March 1869 – 1 January 1944) was an English architect known for imaginatively adapting traditional architectural styles to
the requirements of his era. He designed many English country houses, war memorials and public buildings. In his biography, the writer Christopher Hussey wrote,
"In his lifetime (Lutyens) was widely held to be our greatest architect since Wren if not, as many maintained, his superior". The architectural historian Gavin
Stamp described him as "surely the greatest British architect of the twentieth (or of any other) century".
</item 78>

<item 79>
Downing Park (Newburgh, New York)
Downing Park is the largest of several public parks in the city of Newburgh, New York, United States. The park was designed in the late 19th century by
Frederick Law Olmsted and Calvert Vaux, who gave the design to the city on the condition it would be named after their mentor, Andrew Jackson Downing, a
Newburgh native who had died in a steamboat accident on the Hudson River in 1852.
</item 79>

<item 80>
Linden Hills Library
Linden Hills Library is a public library in the Linden Hills neighborhood of southwest Minneapolis, Minnesota, United States. The branch library originally
opened in 1911 on the first floor of the Lake Harriet Commercial Club building. In 1931, under the leadership of Minneapolis Public Library's chief librarian
Gratia Countryman, the library moved into its own building on 2900 West 43rd Street. Area resident Joseph Victor Vanderbilt designed the library in the Tudor
Revival style. Head librarian Edith Frost served for over thirty years. The library has also hosted community groups such as children's clubs, neighborhood
groups, and women's organizations. The library was listed on the National Register of Historic Places in 2000 and renovated in 2002.
</item 80>

<item 81>
Southeast Library
Southeast Library's building was designed by master architect Ralph Rapson and originally functioned as a credit union for university and state employees. It
opened as a library in 1967. The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December
29, 1966. It opened as the new Southeast Library on December 26, 1967.
</item 81>

<item 82>
Vancouver Community Library
The Vancouver Community Library is a library in Vancouver, Washington, in the United States. Part of the Fort Vancouver Regional Library District, the
83,000-square-foot library is the second largest in the Portland metropolitan area, second to the Central Library in Portland, Oregon. The library's grand
opening was held on July 17, 2011. It is a LEED Gold Certified building.
</item 82>

<item 83>
Kauffmann Memorial
Kauffmann Memorial is a public artwork by American artist William Ordway Partridge, located at Rock Creek Cemetery in Washington, D.C., United States. Kauffmann
Memorial was originally surveyed as part of the Smithsonian's Save Outdoor Sculpture! survey in 1993. The memorial is a tribute and grave for the former owner
of the "Washington Star", Samuel Kauffmann.
</item 83>

<item 84>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 84>

<item 85>
John T. Loughran Bridge
The John T. Loughran Bridge carries U.S. Route 9W (US 9W) over Rondout Creek between Kingston and Port Ewen, New York, United States. It also crosses over Ferry
Street on the Kingston side. It is located just downriver from the historic Kingston-Port Ewen Suspension Bridge, which carried 9W until the Loughran Bridge was
constructed. It is just upriver from where the Rondout empties into the Hudson River.
</item 85>

<item 86>
Eugene P. Ruehlmann
Born in Cincinnati, Ohio, Ruehlmann served in the United States Marine Corps during World War II. Ruehlmann then received his bachelor's degree from the
University of Cincinnati and his law degree from Harvard Law School. He then practiced law. In 1959, Ruehlmann was elected to the Cincinnati City Council and
then served as Mayor of Cincinnati from 1967 to 1971. During his tenure as mayor he oversaw the building of Riverfront Stadium and helped bring the Cincinnati
Bengals to the city. He also made significant efforts to reach out to African American communities in the wake of race riots in 1967. He was a member of the
Republican Party. He died in Cincinnati, Ohio.
</item 86>

<item 87>
Delaware Memorial Bridge
The Delaware Memorial Bridge is a twin suspension bridge crossing the Delaware River. The toll bridges carry Interstate 295 and U.S. Route 40 between Delaware
and New Jersey. The bridge was designed by the firm known today as HNTB with consulting help from engineer Othmar Ammann, whose other designs include the Walt
Whitman Bridge (which is similar in appearance, except for the fact that it is a single span) and Verrazzano-Narrows Bridge. It is also one of only two
crossings of the Delaware River with both U.S. Highway and Interstate Highway designations, the other being the Benjamin Franklin Bridge.
</item 87>

<item 88>
Louisiana Purchase
In 1798, Spain revoked the treaty allowing American use of New Orleans, greatly upsetting Americans. In 1801, Spanish Governor Don Juan Manuel de Salcedo took
over from the Marquess of Casa Calvo, and restored the American right to deposit goods. However, in 1800 Spain had ceded the Louisiana territory back to France
as part of Napoleon's secret Third Treaty of San Ildefonso. The territory nominally remained under Spanish control, until a transfer of power to France on 30
November 1803, just three weeks before the formal cession of the territory to the United States on 20 December 1803. A further ceremony was held in St. Louis a
few months later partially due to winter conditions impeding the arrival of news, Upper Louisiana, regarding the New Orleans formalities. The 9 -- 10 March 1804
event is remembered as Three Flags Day.
</item 88>

<item 89>
Constitutional Convention (United States)
Outside the Convention in Philadelphia, there was a national convening of the Society of the Cincinnati. Washington was said to be embarrassed. The 1776 ``old
republican ''delegates like Elbridge Gerry (MA) found anything military or hereditary anathema. The Presbyterian Synod of Philadelphia and New York convention
was meeting to redefine its Confession, dropping the faith requirement for civil authority to prohibit false worship. Protestant Episcopalian Washington
attended a Roman Catholic Mass and dinner. Revolution veteran Jonas Phillips, of the Mikveh Israel Synagogue, petitioned the Convention to avoid a national oath
including belief in both Old and New Testaments. Merchants of Providence, Rhode Island, petitioned for consideration, though their Assembly had not sent a
delegation.
</item 89>

<item 90>
Yuma County Library District
The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main
Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie
library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions
and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch
Library in downtown Yuma.
</item 90>

<item 91>
Wichita City Carnegie Library Building
The Wichita City Carnegie Library Building located at 220 S. Main Street in Wichita, Kansas, Sedgwick County, Kansas, United States, is a Carnegie library built
in 1915. It was listed on the National Register of Historic Places in 1987. The two-story, limestone Beaux Arts building stands in the southwestern part of
Wichita's central business district, directly south of the old City Hall. Its façade orientation is west. The building measures approximately one hundred and
twenty-eight feet from north to south and eighty-three feet from east to west. After the completion of Wichita's present library in 1966, the Wichita City
Carnegie Library Building served as city offices and the municipal court until the Wichita Omnisphere and Science Center established its tenancy in 1976,
followed by changing tenants.
</item 91>

<item 92>
Signing of the United States Declaration of Independence
The signing of the United States Declaration of Independence occurred primarily on August 2, 1776 at the Pennsylvania State House, Independence Hall in
Philadelphia, Pennsylvania. The 56 delegates to the Second Continental Congress represented the 13 former colonies which had declared themselves the ``United
States of America, ''and they endorsed the Declaration of Independence which the Congress had approved on July 4, 1776. The Declaration proclaimed that the
former Thirteen Colonies then at war with Great Britain were now a sovereign, independent nation and thus no longer a part of the British Empire. The signers'
names are grouped by state, with the exception of President of the Continental Congress John Hancock; the states are arranged geographically from north to
south.
</item 92>

<item 93>
The Hague City Hall
The Hague City Hall is the city hall of The Hague, Netherlands. It was designed in 1986 by American architect Richard Meier and completed in 1995. It is located
in the new city centre, and incorporates the council chamber, the main public library, as well as cafés, exhibition spaces, and a wedding room. At its centre is
a large atrium, flanked by two large slab buildings 10- and 12-storey tall. The library is located at the northwestern end of the building complex in a
semicircular building.
</item 93>

<item 94>
Confederate Arizona
Confederate Arizona, commonly referred to as Arizona Territory, and officially the Territory of Arizona, was a territory claimed by the Confederate States of
America during the American Civil War, between 1861 and 1865. Delegates to secession conventions had voted in March 1861 to secede from the New Mexico Territory
and the United States, and seek to join the Confederacy. It consisted of the portion of the New Mexico Territory south of the 34th parallel, including parts of
the modern states of New Mexico and Arizona. Its capital was Mesilla along the southern border. The Confederate territory overlapped the Arizona Territory later
established by the Union government in 1863.
</item 94>

<item 95>
French and Indian War
The outcome was one of the most significant developments in a century of Anglo - French conflict. France ceded to Great Britain its territory east of the
Mississippi. It ceded French Louisiana west of the Mississippi River (including New Orleans) to its ally Spain in compensation for Spain's loss to Britain of
Florida. (Spain had ceded Florida to Britain in exchange for the return of Havana, Cuba.) France's colonial presence north of the Caribbean was reduced to the
islands of Saint Pierre and Miquelon, confirming Great Britain's position as the dominant colonial power in eastern North America.
</item 95>

<item 96>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 96>

<item 97>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 97>

<item 98>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 98>

<item 99>
Woodchuck Lodge
Woodchuck Lodge, also known as John Burroughs Memorial State Historic Site is in Roxbury in the western Catskills of Delaware County, New York, was a summertime
home of naturalist John Burroughs. He is buried here, at the foot of a rock on which he played as a child. From the gravesite one has a panoramic view of
mountains.
</item 99>

<item 100>
Bridge of Sighs
The Bridge of Sighs (Italian: Ponte dei Sospiri) is a bridge located in Venice, northern Italy. The enclosed bridge is made of white limestone, has windows with
stone bars, passes over the Rio di Palazzo, and connects the New Prison (Prigioni Nuove) to the interrogation rooms in the Doge's Palace. It was designed by
Antonio Contino (whose uncle Antonio da Ponte had designed the Rialto Bridge) and was built in 1600.
</item 100>
=== END ITEM id=4c14c015382156a6 ===
