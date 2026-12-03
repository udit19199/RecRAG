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

This file has 5 items.

=== ITEM id=3e8d5b82fa8e6b14 ===
Gold sentences and facts:
Sentence 0: Ward Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 1,109 and it contained 495 housing units.
  Fact 0.0: Ward Township is one of eleven townships in Randolph County, Indiana.
  Fact 0.1: As of the 2010 census, Ward Township's population was 1,109.
  Fact 0.2: As of the 2010 census, Ward Township contained 495 housing units.
Sentence 1: Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's first capital.
  Fact 1.0: The county's motto is "Where Illinois Began."
  Fact 1.1: The county's motto is owing to its role in the state's history.
  Fact 1.2: The county contains the historically important village of Kaskaskia.
  Fact 1.3: Kaskaskia is Illinois's first capital.
Sentence 2: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 2.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 2.1: The land Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 2.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 2.3: The first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 2.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 2.5: Settlers from Kentucky, Virginia, and as far as North Carolina came to the city.
  Fact 2.6: By 1832, Senator Calhoun had fallen out of favor with the public.
  Fact 2.7: By 1832, the town renamed itself Springfield after Springfield, Massachusetts.
  Fact 2.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley, known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 2.9: Springfield, Massachusetts had built itself up from frontier outpost to national power through ingenuity, an example that the newly named Springfield, Illinois sought to emulate.
  Fact 2.10: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 2.11: Kaskaskia continued as the capital through statehood in 1818 and through the first year as a state in 1819.
  Fact 2.12: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 2.13: Springfield became the third and current capital of Illinois in 1839.
  Fact 2.14: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 2.15: Abraham Lincoln and his associates were nicknamed the "Long Nine" for their combined height of 54 feet (16 m).
Sentence 3: WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
  Fact 3.0: WIZE (1340 AM), branded WIZE AM 1340, is a commercial radio station in Springfield, Ohio.
  Fact 3.1: WIZE is owned by iHeartMedia, Inc. as part of their Dayton cluster.
  Fact 3.2: WIZE's main format is classic country, targeted towards Springfield.
  Fact 3.3: WIZE's transmitter is located in Springfield.
  Fact 3.4: WIZE's former studios are located in Springfield.

Retrieved items:
<item 1>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 1>

<item 2>
Anita, Iowa
Anita is a city in Cass County, Iowa, United States, platted in 1869 and incorporated in 1875. The population was 972 at the 2010 census. Lake Anita State Park
is located just outside the town.
</item 2>

<item 3>
Warsaw
Warsaw remained the capital of the Polish–Lithuanian Commonwealth until 1796, when it was annexed by the Kingdom of Prussia to become the capital of the
province of South Prussia. Liberated by Napoleon's army in 1806, Warsaw was made the capital of the newly created Duchy of Warsaw. Following the Congress of
Vienna of 1815, Warsaw became the centre of the Congress Poland, a constitutional monarchy under a personal union with Imperial Russia. The Royal University of
Warsaw was established in 1816.
</item 3>

<item 4>
Waubonsie State Park
Waubonsie State Park is a state park of Iowa, US, located in the Loess Hills region. It is named for Chief Wabaunsee of Potawatomi tribe.
</item 4>

<item 5>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 5>

<item 6>
Jerome Quinn
Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board
of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
</item 6>

<item 7>
Tucson, Arizona
Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held
in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole
city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same
year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
</item 7>

<item 8>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 8>

<item 9>
Washington (state)
Washington (/ ˈwɒʃɪŋtən / (listen)) is a state in the Pacific Northwest region of the United States. Named after George Washington, the first President of the
United States, the state was made out of the western part of the Washington Territory, which had been ceded by Britain in 1846 in accordance with the Oregon
Treaty in the settlement of the Oregon boundary dispute. It was admitted to the Union as the 42nd state in 1889. Olympia is the state capital. Washington is
sometimes referred to as Washington State or the State of Washington to distinguish it from Washington, D.C., the capital of the U.S., which is often shortened
to Washington.
</item 9>

<item 10>
States of Nigeria
The Federal Capital Territory was established in 1991. In 1987 two new states were established, followed by another nine in 1991, bringing the total to 30. The
latest change, in 1996, resulted in the present number of 36 states.
</item 10>

<item 11>
Nassau Valley Vineyards
Nassau Valley Vineyards was the first winery in the state of Delaware in the United States, and is currently the largest in the state. When jazz singer Peggy
Raley decided to open a winery in Delaware, she first had to get the local state legislature to pass a law allowing wineries in the state. By 1991 she drafted
the necessary legislation, and she obtained a license and opened the vineyard in 1993. Until October 2007, when Pizzadili Winery opened, it was the first and
only winery in the state. There are eight acres of property at the site, and it caters to the beach-bound tourist traffic in the area.
</item 11>

<item 12>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 12>

<item 13>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 13>

<item 14>
Weldon, California
Weldon is a census-designated place (CDP) in Kern County, California, United States. It sits at the southeast tip of Lake Isabella. Weldon is located
east-southeast of Wofford Heights, at an elevation of . The population was 2,642 at the 2010 census, up from 2,387 at the 2000 census.
</item 14>

<item 15>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 15>

<item 16>
Justice, West Virginia
Justice is a census-designated place in Mingo County, West Virginia, United States. Justice is located on U.S. Route 52 southeast of Gilbert. Justice has a post
office with ZIP code 24851. As of the 2010 census, its population was 412.
</item 16>

<item 17>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 17>

<item 18>
WAJI
WAJI (95.1 FM) is a radio station broadcasting an adult contemporary format. Licensed to Fort Wayne, Indiana, United States, the station is currently owned by
Sarkes Tarzian, Inc.
</item 18>

<item 19>
WFMK
WFMK (99.1 FM) is an adult contemporary radio station licensed to East Lansing, Michigan and serving the Lansing radio market. The station is owned by
Townsquare Media and broadcasts in HD radio.
</item 19>

<item 20>
Patch Grove, Wisconsin
Patch Grove is a village in Grant County, Wisconsin, United States. The population was 198 at the 2010 census. The village is located within the Town of Patch
Grove.
</item 20>

<item 21>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 21>

<item 22>
Bartow, West Virginia
Bartow is a census-designated place (CDP) in Pocahontas County, West Virginia, USA. As of the 2010 census, its population was 111.
</item 22>

<item 23>
Waukee High School
Waukee High School (also known as Waukee Senior High School) is a three-year public high school in Waukee, Iowa, United States. The school hosts grades 10-12.
It is run by the Waukee Community School District. Freshmen attend one of two separate 8/9 schools, Prairieview or Timberline.
</item 23>

<item 24>
New Albin, Iowa
New Albin is a city in Iowa Township, Allamakee County, Iowa, United States. It is the farthest northeast town in Iowa, located on the Mississippi River and the
Minnesota border. The population was 522 at the 2010 census.
</item 24>

<item 25>
Świecie County
Świecie County () is a unit of territorial administration and local government (powiat) in Kuyavian-Pomeranian Voivodeship, north-central Poland. It came into
being on January 1, 1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Świecie, which lies
north of Toruń and north-east of Bydgoszcz. The only other town in the county is Nowe, lying north-east of Świecie.
</item 25>

<item 26>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 26>

<item 27>
Falling Waters, West Virginia
Falling Waters is a census-designated place (CDP) on the Potomac River in Berkeley County, West Virginia. It is located along Williamsport Pike (US 11) north of
Martinsburg. According to the 2010 census, Falling Waters has a population of 876. An 1887 "Scientific American" article claimed that the first U.S. railroad
was built in Falling Waters in 1814.
</item 27>

<item 28>
Zilwaukee, Michigan
Zilwaukee is a city in Saginaw County in the U.S. state of Michigan. The 2010 Census places the population at 1,658. The city is adjacent to and was created
from Zilwaukee Township. It is the home of the Zilwaukee Bridge.
</item 28>

<item 29>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 29>

<item 30>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 30>

<item 31>
Candlewick Lake, Illinois
Candlewick Lake is an unincorporated, gated community in Boone County, Illinois, United States. Candlewick Lake is located between Poplar Grove and Timberlane;
the community includes a lake with the same name. It is part of the Rockford, Illinois Metropolitan Statistical Area.
</item 31>

<item 32>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 32>

<item 33>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 33>

<item 34>
WNWZ
WNWZ (1410 AM, "Magic 104.9") is a radio station broadcasting an urban adult contemporary format, licensed to Grand Rapids, Michigan.
</item 34>

<item 35>
Hill, Wisconsin
Hill is a town in Price County, Wisconsin, United States. The population was 364 at the 2000 census. Timms Hill, the highest point in Wisconsin, is located in
the town of Hill.
</item 35>

<item 36>
Wewela, South Dakota
Wewela (Lakota: "wiwíla"; "A spring") is an unincorporated community in Tripp County, South Dakota, United States. Wewela is located on U.S. Route 183 near the
Nebraska border south of Colome.
</item 36>

<item 37>
Central Wisconsin Airport
Central Wisconsin Airport , referred to as "C-Way", is a public airport located southeast of the central business district of Mosinee, in Marathon County,
Wisconsin, United States. It is owned by Marathon County and Portage County. It is included in the Federal Aviation Administration (FAA) National Plan of
Integrated Airport Systems for 2019–2023, in which it is categorized as a non-hub primary commercial service facility. It is the fifth busiest of eight
commercial airports in Wisconsin in terms of passengers served.
</item 37>

<item 38>
WIKK
WIKK (103.5 FM, "The Eagle") is a radio station broadcasting a classic rock format and licensed to serve the community of Newton, Illinois, United States. The
station is currently owned by Forcht Broadcasting and features programming from Westwood One.
</item 38>

<item 39>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 39>

<item 40>
Ward Township, Randolph County, Indiana
Ward Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 1,109 and it contained 495 housing units.
</item 40>

<item 41>
Area codes 715 and 534
North American telephone area codes 715 and 534 are state of Wisconsin area codes covering most of the northern part of the state.
</item 41>

<item 42>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 42>

<item 43>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 43>

<item 44>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 44>

<item 45>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 45>

<item 46>
Wipac
Wipac is a British automotive engineering company based in Buckingham. The company resulted from a merger in 1941 of the British subsidiary of the American
Witherbee Igniter Company (Wico) and British spark plug manufacturer Pacy to become the Wico-Pacy in Bletchley before eventually becoming the Wipac brand which
became well known in the UK for car and motorbike accessories including driving lamps and windscreen wiper blades. Wipac moved to Buckingham in 1959 with 500
employees.
</item 46>

<item 47>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 47>

<item 48>
Wausaukee (town), Wisconsin
Wausaukee is a town in Marinette County, Wisconsin, United States. The estimated population was 573 in 2011. The Village of Wausaukee is located within the
town. The unincorporated community of Cedarville is located partially in the town.
</item 48>

<item 49>
Aurora, Waushara County, Wisconsin
Aurora is a town in Waushara County, Wisconsin, United States. The population was 971 at the 2000 census. The unincorporated community of Auroraville is located
in the town, and the city of Berlin is adjacent to the town.
</item 49>

<item 50>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 50>
=== END ITEM id=3e8d5b82fa8e6b14 ===

=== ITEM id=b4c3b482569c071a ===
Gold sentences and facts:
Sentence 0: Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''. Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
  Fact 0.0: Sylvester is a name derived from the Latin adjective silvestris meaning wooded or wild.
  Fact 0.1: The Latin adjective silvestris derives from the noun silva meaning woodland.
  Fact 0.2: Classical Latin spells this name with i.
  Fact 0.3: In Classical Latin, y represented a separate sound distinct from i.
  Fact 0.4: The Classical Latin y sound was not a native Latin sound but was used in transcriptions of foreign words.
  Fact 0.5: After the Classical period, y came to be pronounced as i.
  Fact 0.6: Spellings with Sylv- in place of Silv- date from after the Classical period.
Sentence 1: In 768 Pepin's son Charlemagne became King of the Franks and began an extensive expansion of the realm. He eventually incorporated the territories of present - day France, Germany, northern Italy, and beyond, linking the Frankish kingdom with Papal lands. On Christmas Day of 800, Pope Leo III crowned Charlemagne emperor, restoring the title in the West for the first time in over three centuries.
  Fact 1.0: In 768 Pepin's son Charlemagne became King of the Franks.
  Fact 1.1: Charlemagne began an extensive expansion of the realm.
  Fact 1.2: Charlemagne eventually incorporated the territories of present-day France, Germany, northern Italy, and beyond.
  Fact 1.3: Charlemagne's realm linked the Frankish kingdom with Papal lands.
  Fact 1.4: On Christmas Day of 800, Pope Leo III crowned Charlemagne emperor.
  Fact 1.5: The coronation of Charlemagne restored the imperial title in the West for the first time in over three centuries.
Sentence 2: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 2.0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the Carolingian Renaissance.
  Fact 2.1: Literacy increased during the Carolingian Renaissance.
  Fact 2.2: Development in the arts, architecture and jurisprudence increased during the Carolingian Renaissance.
  Fact 2.3: Liturgical and scriptural studies increased during the Carolingian Renaissance.
  Fact 2.4: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 2.5: Alcuin brought the education available in the monasteries of Northumbria to Aachen.
  Fact 2.6: Charlemagne's chancery, or writing office, made use of a new script today known as Carolingian minuscule.
  Fact 2.7: Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 2.8: Charlemagne sponsored changes in church liturgy.
  Fact 2.9: Charlemagne imposed the Roman form of church service on his domains.
  Fact 2.10: Charlemagne imposed Gregorian chant in liturgical music for the churches.
  Fact 2.11: An important activity for scholars during the Carolingian Renaissance was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning.
  Fact 2.12: New works on religious topics and schoolbooks were also produced during the Carolingian Renaissance.
  Fact 2.13: Grammarians of the period modified the Latin language.
  Fact 2.14: Grammarians changed Latin from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government.
  Fact 2.15: By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.

Retrieved items:
<item 1>
Holy Roman Emperor
Emperor of the Holy Roman Empire Romanorum Imperator Imperial Double - headed Reichsadler used by the Habsburg emperors of the early modern period Last in
Office Francis II 5 July 1792 -- 6 August 1806 Details Style His Imperial Majesty First monarch Charlemagne Last monarch Francis II Formation 25 December 800
Abolition 6 August 1806 Appointer see Coronation of the Holy Roman Emperor
</item 1>

<item 2>
Charlemagne
Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards
from 774, and Holy Roman Emperor from 800. He united much of western and central Europe during the early Middle Ages. He was the first recognized emperor to
rule from western Europe since the fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the
Carolingian Empire. He was later invalidly canonized by the antipope Paschal III.
</item 2>

<item 3>
Middle Ages
Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and
comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de
geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth
(d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von
Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the
kings of England.
</item 3>

<item 4>
Middle Ages
By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
</item 4>

<item 5>
Middle Ages
Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did
development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen
and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as
Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy,
imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for
scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning.
New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of
the Roman Empire into a more flexible form to fit the needs of the church and government.
</item 5>

<item 6>
Slavs
The word slovo ("word") and the related slava ("fame") and slukh ("hearing") originate from the Proto-Indo-European root *ḱlew- ("be spoken of, fame"), cognate
with Ancient Greek κλῆς (klês - "famous"), whence the name Pericles, and Latin clueo ("be called"), and English loud.
</item 6>

<item 7>
Normans
The Normans (Norman: Nourmands; French: Normands; Latin: Normanni) were the people who in the 10th and 11th centuries gave their name to Normandy, a region in
France. They were descended from Norse ("Norman" comes from "Norseman") raiders and pirates from Denmark, Iceland and Norway who, under their leader Rollo,
agreed to swear fealty to King Charles III of West Francia. Through generations of assimilation and mixing with the native Frankish and Roman-Gaulish
populations, their descendants would gradually merge with the Carolingian-based cultures of West Francia. The distinct cultural and ethnic identity of the
Normans emerged initially in the first half of the 10th century, and it continued to evolve over the succeeding centuries.
</item 7>

<item 8>
Normans
The Norman dynasty had a major political, cultural and military impact on medieval Europe and even the Near East. The Normans were famed for their martial
spirit and eventually for their Christian piety, becoming exponents of the Catholic orthodoxy into which they assimilated. They adopted the Gallo-Romance
language of the Frankish land they settled, their dialect becoming known as Norman, Normaund or Norman French, an important literary language. The Duchy of
Normandy, which they formed by treaty with the French crown, was a great fief of medieval France, and under Richard I of Normandy was forged into a cohesive and
formidable principality in feudal tenure. The Normans are noted both for their culture, such as their unique Romanesque architecture and musical traditions, and
for their significant military accomplishments and innovations. Norman adventurers founded the Kingdom of Sicily under Roger II after conquering southern Italy
on the Saracens and Byzantines, and an expedition on behalf of their duke, William the Conqueror, led to the Norman conquest of England at the Battle of
Hastings in 1066.
</item 8>

<item 9>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 9>

<item 10>
Holy Roman Empire
In 768 Pepin's son Charlemagne became King of the Franks and began an extensive expansion of the realm. He eventually incorporated the territories of present -
day France, Germany, northern Italy, and beyond, linking the Frankish kingdom with Papal lands. On Christmas Day of 800, Pope Leo III crowned Charlemagne
emperor, restoring the title in the West for the first time in over three centuries.
</item 10>

<item 11>
Germans
By the Middle Ages, large numbers of Jews lived in the Holy Roman Empire and had assimilated into German culture, including many Jews who had previously
assimilated into French culture and had spoken a mixed Judeo-French language. Upon assimilating into German culture, the Jewish German peoples incorporated
major parts of the German language and elements of other European languages into a mixed language known as Yiddish. However tolerance and assimilation of Jews
in German society suddenly ended during the Crusades with many Jews being forcefully expelled from Germany and Western Yiddish disappeared as a language in
Germany over the centuries, with German Jewish people fully adopting the German language.
</item 11>

<item 12>
Middle Ages
The ecclesiastical structure of the Roman Empire survived the movements and invasions in the west mostly intact, but the papacy was little regarded, and few of
the western bishops looked to the bishop of Rome for religious or political leadership. Many of the popes prior to 750 were more concerned with Byzantine
affairs and eastern theological controversies. The register, or archived copies of the letters, of Pope Gregory the Great (pope 590–604) survived, and of those
more than 850 letters, the vast majority were concerned with affairs in Italy or Constantinople. The only part of Western Europe where the papacy had influence
was Britain, where Gregory had sent the Gregorian mission in 597 to convert the Anglo-Saxons to Christianity. Irish missionaries were most active in Western
Europe between the 5th and the 7th centuries, going first to England and Scotland and then on to the continent. Under such monks as Columba (d. 597) and
Columbanus (d. 615), they founded monasteries, taught in Latin and Greek, and authored secular and religious works.
</item 12>

<item 13>
Switzerland
In the Early Middle Ages, from the end of the 4th century, the western extent of modern-day Switzerland was part of the territory of the Kings of the
Burgundians. The Alemanni settled the Swiss plateau in the 5th century and the valleys of the Alps in the 8th century, forming Alemannia. Modern-day Switzerland
was therefore then divided between the kingdoms of Alemannia and Burgundy. The entire region became part of the expanding Frankish Empire in the 6th century,
following Clovis I's victory over the Alemanni at Tolbiac in 504 AD, and later Frankish domination of the Burgundians.
</item 13>

<item 14>
Sylvester
Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''.
Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions
of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
</item 14>

<item 15>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 15>

<item 16>
Toul
In 612, King Theudebert II of Austrasia was defeated by King Theuderic II of Burgundy near Toul. By the Treaty of Meerssen of 870, Toul became part of East
Francia, the later Holy Roman Empire. During the High Middle Ages, it became a Free Imperial City. Toul was annexed to France by King Henry II in 1552; this was
recognized by the Holy Roman Empire in the Peace of Westphalia of 1648. It then was a part of the French province of the Three Bishoprics.
</item 16>

<item 17>
Charlemagne
Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards
from 774 and Holy Roman Emperor from 800. He united much of Europe during the early Middle Ages. He was the first recognised emperor in western Europe since the
fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the Carolingian Empire.
</item 17>

<item 18>
Middle Ages
Depopulation, deurbanisation, invasion, and movement of peoples, which had begun in Late Antiquity, continued in the Early Middle Ages. The barbarian invaders,
including various Germanic peoples, formed new kingdoms in what remained of the Western Roman Empire. In the 7th century, North Africa and the Middle East—once
part of the Eastern Roman Empire—came under the rule of the Caliphate, an Islamic empire, after conquest by Muhammad's successors. Although there were
substantial changes in society and political structures, the break with Antiquity was not complete. The still-sizeable Byzantine Empire survived in the east and
remained a major power. The empire's law code, the Code of Justinian, was rediscovered in Northern Italy in 1070 and became widely admired later in the Middle
Ages. In the West, most kingdoms incorporated the few extant Roman institutions. Monasteries were founded as campaigns to Christianise pagan Europe continued.
The Franks, under the Carolingian dynasty, briefly established the Carolingian Empire during the later 8th and early 9th century.
</item 18>

<item 19>
Middle Ages
The coronation of Charlemagne as emperor on Christmas Day 800 is regarded as a turning point in medieval history, marking a return of the Western Roman Empire,
since the new emperor ruled over much of the area previously controlled by the western emperors. It also marks a change in Charlemagne's relationship with the
Byzantine Empire, as the assumption of the imperial title by the Carolingians asserted their equivalence to the Byzantine state. There were several differences
between the newly established Carolingian Empire and both the older Western Roman Empire and the concurrent Byzantine Empire. The Frankish lands were rural in
character, with only a few small cities. Most of the people were peasants settled on small farms. Little trade existed and much of that was with the British
Isles and Scandinavia, in contrast to the older Roman Empire with its trading networks centred on the Mediterranean. The empire was administered by an itinerant
court that travelled with the emperor, as well as approximately 300 imperial officials called counts, who administered the counties the empire had been divided
into. Clergy and local bishops served as officials, as well as the imperial officials called missi dominici, who served as roving inspectors and
troubleshooters.
</item 19>

<item 20>
Czech language
Around the sixth century AD, a tribe of Slavs arrived in a portion of Central Europe. According to legend they were led by a hero named Čech, from whom the word
"Czech" derives. The ninth century brought the state of Great Moravia, whose first ruler (Rastislav of Moravia) invited Byzantine ruler Michael III to send
missionaries in an attempt to reduce the influence of East Francia on religious and political life in his country. These missionaries, Constantine and
Methodius, helped to convert the Czechs from traditional Slavic paganism to Christianity and established a church system. They also brought the Glagolitic
alphabet to the West Slavs, whose language was previously unwritten. This language, later known as Proto-Czech, was beginning to separate from its fellow West
Slavic hatchlings Proto-Slovak, Proto-Polish and Proto-Sorbian. Among other features, Proto-Czech was marked by its ephemeral use of the voiced velar fricative
consonant (/ɣ/) and consistent stress on the first syllable.
</item 20>
=== END ITEM id=b4c3b482569c071a ===

=== ITEM id=894f821c0fad8545 ===
Gold sentences and facts:
Sentence 0: In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his different experiences all together in different verses.
  Fact 0.0: Jay-Z gave an interview with Bill Maher.
  Fact 0.1: In the interview, Jay-Z stated that the song was actually inspired by three different relationships Jay-Z had in the past.
  Fact 0.2: Jay-Z wrote about his different experiences together in different verses of the song.
Sentence 1: Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable", and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther (2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce (2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies (Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by its experimental production and exploration of darker themes.
  Fact 1.0: Destiny's Child disbanded in June 2005.
  Fact 1.1: Following the disbandment of Destiny's Child in June 2005, Beyoncé released her second solo album, B'Day, in 2006.
  Fact 1.2: Beyoncé's album B'Day contained the hits 'Déjà Vu', 'Irreplaceable', and 'Beautiful Liar'.
  Fact 1.3: Beyoncé also ventured into acting.
  Fact 1.4: Beyoncé received a Golden Globe nomination for her performance in Dreamgirls (2006).
  Fact 1.5: Beyoncé had a starring role in The Pink Panther (2006).
  Fact 1.6: Beyoncé had a starring role in Obsessed (2009).
  Fact 1.7: Beyoncé's marriage to rapper Jay Z influenced her third album, I Am... Sasha Fierce (2008).
  Fact 1.8: Beyoncé's portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce (2008).
  Fact 1.9: The album I Am... Sasha Fierce (2008) saw the birth of Beyoncé's alter-ego Sasha Fierce.
  Fact 1.10: I Am... Sasha Fierce earned a record-setting six Grammy Awards in 2010.
  Fact 1.11: The six Grammy Awards won by I Am... Sasha Fierce included Song of the Year for 'Single Ladies (Put a Ring on It)'.
  Fact 1.12: Beyoncé took a hiatus from music in 2010.
  Fact 1.13: Beyoncé took over management of her career in 2010.
  Fact 1.14: Beyoncé's fourth album, 4 (2011), was subsequently mellower in tone.
  Fact 1.15: Beyoncé's fourth album, 4 (2011), explored 1970s funk, 1980s pop, and 1990s soul.
  Fact 1.16: Beyoncé's fifth studio album, Beyoncé (2013), was critically acclaimed.
  Fact 1.17: Beyoncé (2013) was distinguished from previous releases by its experimental production.
  Fact 1.18: Beyoncé (2013) was distinguished from previous releases by its exploration of darker themes.

Retrieved items:
<item 1>
Beyoncé
The album earned Beyoncé a then record - tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance
for`` Dangerously in Love 2'', Best R&B Song and Best Rap / Sung Collaboration for ``Crazy in Love '', and Best R&B Performance by a Duo or Group with Vocals
for`` The Closer I Get to You'' with Luther Vandross. During the ceremony, she performed with Prince.
</item 1>

<item 2>
Graph query row:
entity: Song Cry
relationship: CREATED
fact: None
role: None
relationship_detail: None
relation: None
connected_entity: Jay-Z
</item 2>

<item 3>
Beyoncé
Beyoncé Giselle Knowles - Carter (/ biːˈjɒnseɪ /; born September 4, 1981) is an American singer, songwriter, performer, and actress. Born and raised in Houston,
Texas, Beyoncé performed in various singing and dancing competitions as a child. She rose to fame in the late 1990s as lead singer of the R&B girl - group
Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best - selling girl groups in history. Their hiatus saw Beyoncé's
theatrical film debut in Austin Powers in Goldmember (2002) and the release of her debut album, Dangerously in Love (2003). The album established her as a solo
artist worldwide, debuting at number one on the US Billboard 200 chart and earning five Grammy Awards, and featured the Billboard Hot 100 number one singles
``Crazy in Love ''and`` Baby Boy''.
</item 3>

<item 4>
Beyoncé
Beyoncé Giselle Knowles-Carter (/biːˈjɒnseɪ/ bee-YON-say) (born September 4, 1981) is an American singer, songwriter, record producer and actress. Born and
raised in Houston, Texas, she performed in various singing and dancing competitions as a child, and rose to fame in the late 1990s as lead singer of R&B
girl-group Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best-selling girl groups of all time. Their hiatus saw
the release of Beyoncé's debut album, Dangerously in Love (2003), which established her as a solo artist worldwide, earned five Grammy Awards and featured the
Billboard Hot 100 number-one singles "Crazy in Love" and "Baby Boy".
</item 4>

<item 5>
Beyoncé
Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable",
and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther
(2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce
(2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies
(Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in
tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by
its experimental production and exploration of darker themes.
</item 5>

<item 6>
Beyoncé
At the 57th Annual Grammy Awards in February 2015, Beyoncé was nominated for six awards, ultimately winning three: Best R&B Performance and Best R&B Song for
"Drunk in Love", and Best Surround Sound Album for Beyoncé. She was nominated for Album of the Year but the award was won by Beck for his Morning Phase album.
In August, the cover of the September issue of Vogue magazine was unveiled online, Beyoncé as the cover star, becoming the first African-American artist and
third African-American woman in general to cover the September issue. She headlined the 2015 Made in America festival in early September and also the Global
Citizen Festival later that month. Beyoncé made an uncredited featured appearance on the track "Hymn for the Weekend" by British rock band Coldplay, on their
seventh studio album A Head Full of Dreams (2015), which saw release in December. On January 7, 2016, Pepsi announced Beyoncé would perform alongside Coldplay
at Super Bowl 50 in February. Knowles has previously performed at four Super Bowl shows throughout her career, serving as the main headliner of the 47th Super
Bowl halftime show in 2013.
</item 6>

<item 7>
Beyoncé
Beyoncé Giselle Knowles was born in Houston, Texas, to Celestine Ann "Tina" Knowles (née Beyincé), a hairdresser and salon owner, and Mathew Knowles, a Xerox
sales manager. Beyoncé's name is a tribute to her mother's maiden name. Beyoncé's younger sister Solange is also a singer and a former member of Destiny's
Child. Mathew is African-American, while Tina is of Louisiana Creole descent (with African, Native American, French, Cajun, and distant Irish and Spanish
ancestry). Through her mother, Beyoncé is a descendant of Acadian leader Joseph Broussard. She was raised in a Methodist household.
</item 7>

<item 8>
Beyoncé
The feminism and female empowerment themes on Beyoncé's second solo album B'Day were inspired by her role in Dreamgirls and by singer Josephine Baker. Beyoncé
paid homage to Baker by performing "Déjà Vu" at the 2006 Fashion Rocks concert wearing Baker's trademark mini-hula skirt embellished with fake bananas.
Beyoncé's third solo album I Am... Sasha Fierce was inspired by Jay Z and especially by Etta James, whose "boldness" inspired Beyoncé to explore other musical
genres and styles. Her fourth solo album, 4, was inspired by Fela Kuti, 1990s R&B, Earth, Wind & Fire, DeBarge, Lionel Richie, Teena Marie with additional
influences by The Jackson 5, New Edition, Adele, Florence and the Machine, and Prince.
</item 8>

<item 9>
Beyoncé
A self-described "modern-day feminist", Beyoncé creates songs that are often characterized by themes of love, relationships, and monogamy, as well as female
sexuality and empowerment. On stage, her dynamic, highly choreographed performances have led to critics hailing her as one of the best entertainers in
contemporary popular music. Throughout a career spanning 19 years, she has sold over 118 million records as a solo artist, and a further 60 million with
Destiny's Child, making her one of the best-selling music artists of all time. She has won 20 Grammy Awards and is the most nominated woman in the award's
history. The Recording Industry Association of America recognized her as the Top Certified Artist in America during the 2000s decade. In 2009, Billboard named
her the Top Radio Songs Artist of the Decade, the Top Female Artist of the 2000s and their Artist of the Millennium in 2011. Time listed her among the 100 most
influential people in the world in 2013 and 2014. Forbes magazine also listed her as the most powerful female musician of 2015.
</item 9>

<item 10>
Song Cry
In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his
different experiences all together in different verses.
</item 10>
=== END ITEM id=894f821c0fad8545 ===

=== ITEM id=4dac809c7cfe484c ===
Gold sentences and facts:
Sentence 0: Night Rocker is the debut studio album by the American actor David Hasselhoff. It was released in January 1985 on Silver Blue Records, produced by record producer Joel Diamond.
  Fact 0.0: Night Rocker is the debut studio album by David Hasselhoff.
  Fact 0.1: David Hasselhoff is an American actor.
  Fact 0.2: Night Rocker was released in January 1985 on Silver Blue Records.
  Fact 0.3: Night Rocker was produced by record producer Joel Diamond.
Sentence 1: Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless. An original character since the show's inception, the role was played by William Gray Espy from March 26, 1973 to July 1975, and David Hasselhoff from 1975 to May 1982. Espy briefly reprised the character from February 28, 2003 to March 5, 2003, and Hasselhoff briefly reprised the role from June 15 -- 21, 2010.
  Fact 1.0: Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless.
  Fact 1.1: Snapper Foster has been an original character since the show's inception.
  Fact 1.2: William Gray Espy played Snapper Foster from March 26, 1973 to July 1975.
  Fact 1.3: David Hasselhoff played Snapper Foster from 1975 to May 1982.
  Fact 1.4: William Gray Espy briefly reprised Snapper Foster from February 28, 2003 to March 5, 2003.
  Fact 1.5: David Hasselhoff briefly reprised Snapper Foster from June 15 to 21, 2010.

Retrieved items:
<item 1>
Jess Walton
Jess Walton (born February 18, 1949) is an American actress, best known for her role as Jill Abbott on the CBS soap opera, The Young and the Restless.
</item 1>

<item 2>
Scotty Grainger
Scott ``Scotty ''Grainger, Jr. is a fictional character from the CBS soap opera The Young and the Restless. He was played by actor Blair Redford from July 2005
until January 2006. In January 2017, Soap Opera Digest announced that Daniel Hall had been recast in the role.
</item 2>

<item 3>
Marla Adams
Marla Adams (born August 28, 1938; Ocean City, New Jersey) is an American television actress, best known for her roles as Belle Clemens on The Secret Storm,
from 1968 to 1974, and as Dina Abbott Mergeron on The Young and the Restless. As Belle Clemens, she was the show's reigning villainess for the last years of its
run, stopping at almost nothing to destroy the life of the show's leading heroine, Amy Ames. Like Vicky and Dorian later on One Life to Live, the two rivals
were at one time related through marriage. As Dina Abbott on The Young and the Restless from 1983 to 1986, in 1991 and again in 1996, she caused major
disruptions in the lives of her three children and ex-husband John Abbott and his wife Jill. She reprised her role as Dina for three episodes on The Young and
the Restless in 2008 when Katharine Chancellor was presumed dead. In May 2017, Adams returned to The Young and the Restless. The following March, Adams'
performance garnered her an Emmy Nomination for Best Supporting Actress.
</item 3>

<item 4>
Snapper Foster
Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless. An original character since the show's inception, the role was
played by William Gray Espy from March 26, 1973 to July 1975, and David Hasselhoff from 1975 to May 1982. Espy briefly reprised the character from February 28,
2003 to March 5, 2003, and Hasselhoff briefly reprised the role from June 15 -- 21, 2010.
</item 4>

<item 5>
Eric Forrester
Eric Forrester is a fictional character from the American CBS Daytime soap opera "The Bold and the Beautiful", played by John McCook. He made his debut screen
appearance on March 23, 1987, the show's first episode. The character appeared briefly on "The Young and the Restless" in 1993, 1995, 1996, 2005, 2008, 2013,
and 2017. McCook had also played Lance Prentiss from 1976 to 1980.
</item 5>

<item 6>
Beau Kazer
Beau Kazer (May 22, 1951 -- December 30, 2014) was a Canadian actor who worked primarily on television. He was best known for his recurring role as Brock
Reynolds on the American soap opera The Young and the Restless.
</item 6>

<item 7>
Michael Baldwin
Michael Baldwin is a fictional character from the CBS soap opera "The Young and the Restless". The role is portrayed by Christian LeBlanc, originally from
November 26, 1991 to July 7, 1993, and again since April 25, 1997.
</item 7>

<item 8>
List of The Young and the Restless cast members
The Young and the Restless is an American television soap opera, created by William J. Bell and Lee Phillip Bell for CBS. It first aired on March 26, 1973. The
longest - running current cast member is Doug Davidson, who has portrayed private investigator Paul Williams since May 23, 1978. Jeanne Cooper, who portrayed
the soap opera's matriarch Katherine Chancellor, holds the record for the series' longest - running cast member, airing from November 1973 until her death in
May 2013. Melody Thomas Scott and Eric Braeden, who portray Nikki and Victor Newman, are the second and third longest - running cast members, having joined in
February 1979 and February 1980, respectively. Kate Linder has portrayed Esther Valentine since April 1982, and rounds out the series' top four longest -
running cast members. The following list is of cast members who are currently on the show: both main and recurring members, as well as those who are debuting,
departing or returning from the series.
</item 8>

<item 9>
The Young and the Restless
The Young and the Restless (often abbreviated as Y&R) is an American television soap opera created by William J. Bell and Lee Phillip Bell for CBS. The show is
set in a fictionalized version of Genoa City, Wisconsin. First broadcast on March 26, 1973, "The Young and the Restless" was originally broadcast as half-hour
episodes, five times a week. The show expanded to one-hour episodes on February 4, 1980. In 2006, the series began airing encore episodes weeknights on SOAPnet
until 2013, when it moved to TVGN (now Pop). As of July 1, 2013, Pop still airs the encore episodes on weeknights. The series is also syndicated
internationally.
</item 9>

<item 10>
Night Rocker
Night Rocker is the debut studio album by the American actor David Hasselhoff. It was released in January 1985 on Silver Blue Records, produced by record
producer Joel Diamond.
</item 10>
=== END ITEM id=4dac809c7cfe484c ===

=== ITEM id=97241c56d114e3a0 ===
Gold sentences and facts:
Sentence 0: Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01 - 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November 17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008 (2008 - 11 - 14) 7 31 February 20, 2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 - 01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18) November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017 - 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
  Fact 0.0: The season table lists seasons with episode counts, first aired dates, and last aired dates.
  Fact 0.1: One season had 20 episodes, first aired February 21, 2003, and last aired September 26, 2003.
  Fact 0.2: One season had 23 episodes, first aired January 16, 2004, and last aired November 5, 2004.
  Fact 0.3: One season had 23 episodes, first aired February 18, 2005, and last aired November 4, 2005.
  Fact 0.4: One season had 24 episodes, first aired February 17, 2006, and last aired November 17, 2006.
  Fact 0.5: One season had 24 episodes, first aired February 16, 2007, and last aired November 2, 2007.
  Fact 0.6: One season had 27 episodes, first aired January 11, 2008, and last aired November 14, 2008.
  Fact 0.7: One season had 31 episodes, first aired February 20, 2009, and last aired October 16, 2009.
  Fact 0.8: One season had 25 episodes, first aired February 19, 2010, and last aired November 12, 2010.
  Fact 0.9: One season had 35 episodes, first aired January 14, 2011, and last aired November 11, 2011.
  Fact 0.10: One season had 35 episodes, first aired January 13, 2012, and last aired November 16, 2012.
  Fact 0.11: One season had 35 episodes, first aired January 18, 2013, and last aired November 22, 2013.
  Fact 0.12: One season had 35 episodes, first aired January 17, 2014, and last aired November 21, 2014.
  Fact 0.13: One season had 35 episodes, first aired January 9, 2015, and last aired November 20, 2015.
  Fact 0.14: One season had 38 episodes, first aired January 15, 2016, and last aired November 11, 2016.
  Fact 0.15: One season had 35 episodes, first aired January 20, 2017, and last aired November 17, 2017.
  Fact 0.16: One season had TBA episodes, first aired January 19, 2018, with its last airing to be announced (TBA).
Sentence 1: The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher. It is the sequel to his 2005 book, "". The book was published in late 2011 by Blue Rider Press, an imprint of Penguin Books.
  Fact 1.0: The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher.
  Fact 1.1: The New New Rules is the sequel to Bill Maher's 2005 book.
  Fact 1.2: The New New Rules was published in late 2011.
  Fact 1.3: The New New Rules was published by Blue Rider Press.
  Fact 1.4: Blue Rider Press is an imprint of Penguin Books.

Retrieved items:
<item 1>
This Is Us
Most episodes feature a storyline taking place in the present (2016 -- 2018, contemporaneous with airing) and a storyline taking place at a set time in the
past; but some episodes are set in one time period or use multiple flashback time periods. Flashbacks often focus on Jack and Rebecca c. 1980 both before and
after their babies' birth, or on the family when the Big Three are children (at least ages 8 -- 10) or adolescents; these scenes usually take place in
Pittsburgh, where the Big Three are born and raised. Various other time periods and locations have also served as settings. Recently, the show has flashed back
to follow the lives of newer characters, such as Randall's foster child, Deja. As adults, Kate lives in Los Angeles, Randall and his family are in New Jersey,
and Kevin relocates from Los Angeles to New York City.
</item 1>

<item 2>
The Breakfast Club (radio show)
The Breakfast Club is an American syndicated radio show based in New York City hosted by DJ Envy, Angela Yee and Charlamagne tha God. It currently airs in 50
plus markets around the country and on REVOLT every morning. Common topics of discussion on the show are celebrity gossip (especially in the hip hop industry),
progressive politics, sexual and dating issues.
</item 2>

<item 3>
The New New Rules
The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher. It is the sequel to his 2005 book, "". The book was
published in late 2011 by Blue Rider Press, an imprint of Penguin Books.
</item 3>

<item 4>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 4>

<item 5>
RuPaul's Drag Race (season 6)
RuPaul's Drag Race Season 6 Broadcast from February 24 (2014 - 02 - 24) -- May 19, 2014 (2014 - 05 - 19) Judges RuPaul Michelle Visage Santino Rice Host (s)
RuPaul Broadcaster Logo Competitors 14 Winner Bianca Del Rio Origin New York, NY Runner - up Adore Delano Courtney Act Chronology ◀ Season 6 ▶
</item 5>

<item 6>
Real Time with Bill Maher
Real Time with Bill Maher is a talk show that airs weekly on HBO, hosted by comedian and political satirist Bill Maher. Much like his previous series
"Politically Incorrect" on Comedy Central and later ABC, "Real Time" features a panel of guests who discuss current events in politics and the media. Unlike the
previous show, guests are usually better versed in the subject matter: more experts such as journalists, professors, and politicians participate in the panel,
and fewer actors and celebrities are included.
</item 6>

<item 7>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 TBA January 20, 2017
(2017 - 01 - 20) TBA
</item 7>

<item 8>
Dancing with the Stars (American season 24)
Episode Air date Rating / Share (18 -- 49) Viewers (millions) 18 -- 49 rank (Weekly) DVR 18 -- 49 DVR Viewers (millions) Total 18 -- 49 Total Viewers ``Week 1:
Premiere ''March 20, 2017 2.1 7 12.09 6 (tied) N / A 2.18 N / A 14.27`` Week 2'' March 27, 2017 1.7 6 11.12 11 (tied) N / A N / A N / A N / A ``Week 3: Vegas
Night ''April 3, 2017 1.5 5 10.47 13 (tied) N / A N / A N / A N / A`` Week 4: Most Memorable Year Night'' April 10, 2017 1.6 6 10.31 6 (tied) N / A 1.85 N / A
12.16 5 ``Week 5: Disney Night ''April 17, 2017 1.
</item 8>

<item 9>
The Gossip Game
The Gossip Game is an American reality television series on VH1 that debuted on April 1, 2013, and chronicles the lives of seven media personalities who cover
the urban entertainment market and reside in New York City. Cast member Vivian Billings confirmed via her blog in June 2013 that the series will not be
returning for a second season.
</item 9>

<item 10>
Real Time with Bill Maher
2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 -
01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18)
November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November
20,
</item 10>

<item 11>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 11>

<item 12>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 12>

<item 13>
This Is Your Life
This Is Your Life was an American reality documentary series broadcast on NBC radio from 1948 to 1952, and on NBC television from 1952 to 1961. It was
originally hosted by its creator and producer Ralph Edwards. In the program, the host would surprise guests and then take them through a retrospective of their
lives in front of an audience, including appearances by colleagues, friends, and family. Edwards revived the show in 1971 -- 1972, and Joseph Campanella hosted
a version in 1983. Edwards returned for some specials in the late 1980s, before his death in 2005.
</item 13>

<item 14>
Normal (New Girl)
Fox subsequently released a set of official rules for the game, which can be summarized ``There are no real rules ''. The characters also played True American
in`` Cooler'', the 15th episode of the second season, in ``Mars Landing '', the 20th episode of the third season and in`` Wedding Eve'' the 21st episode of the
fifth season.
</item 14>

<item 15>
Normal (New Girl)
After ``Normal ''aired, internet sources began to summarize the rules for True American, which the characters described as a mix of a drinking game and Candy
Land where the floor is lava; it also involves shouting the names of American presidents. The idea of True American came from a New Girl writer who played a
similar game in college. As she could not remember the game's exact rules, the writers focused on making the game as funny on the page as possible, but only
established chanting`` JFK! FDR!'' and walking on chairs. As the cast did not understand the game during shooting, the writers created more rules on the spot,
advised the actors to ``have fun, dig in, jump in ''and play it as if`` they'd been playing this thing for years and years and years.'' The high - energy feel
of the game and the amounts of coverage made filming True American more challenging for the actors than normal episodes. Producers Dave Finkel, Brett Baer, and
writer Luvh Rakhe, came up with most of the obscure American history facts, but much was cut from the finished episode.
</item 15>

<item 16>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 16>

<item 17>
The Challenge (TV series)
The Challenge (originally known as Road Rules: All Stars, followed by Real World / Road Rules Challenge) is a reality game show on MTV that is spun off from the
network's two reality shows, Real World and Road Rules. It features alumni from these two shows, in addition to first - time cast members called 'Fresh Meat',
alumni from Are You the One?, and relatives of these cast members called 'Bloodlines', competing against one another for a cash prize. The Challenge is
currently hosted by T.J. Lavin. The series premiered on June 1, 1998. The title of the show was originally Road Rules: All Stars before it was renamed Real
World / Road Rules Challenge by the show's 2nd season, then later abridged to simply The Challenge by the show's 19th season. The series initially used no hosts
but instead a former cast member who had been kicked off his or her season, providing assignments as ``Mr. ''or`` Ms. Big'' (David ``Puck ''Rainey, David
Edwards, and Gladys Sanabria served this role).
</item 17>

<item 18>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017
- 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
</item 18>
=== END ITEM id=97241c56d114e3a0 ===
