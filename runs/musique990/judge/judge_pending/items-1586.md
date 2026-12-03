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

=== ITEM id=51305d5424da788f ===
Gold sentences and facts:
Sentence 0: A variety of industries benefit from hunting and support hunting on economic grounds. In Tanzania, it is estimated that a safari hunter spends fifty to one hundred times that of the average ecotourist. While the average photo tourist may seek luxury accommodation, the average safari hunter generally stays in tented camps. Safari hunters are also more likely to use remote areas, uninviting to the typical ecotourist. Advocates argue that these hunters allow for anti-poaching activities and revenue for local communities.[citation needed]
  Fact 0.0: A variety of industries benefit from hunting.
  Fact 0.1: A variety of industries support hunting on economic grounds.
  Fact 0.2: In Tanzania, it is estimated that a safari hunter spends fifty to one hundred times that of the average ecotourist.
  Fact 0.3: While the average photo tourist may seek luxury accommodation, the average safari hunter generally stays in tented camps.
  Fact 0.4: Safari hunters are more likely to use remote areas, which are uninviting to the typical ecotourist.
  Fact 0.5: Advocates argue that safari hunters allow for anti-poaching activities.
  Fact 0.6: Advocates argue that safari hunters provide revenue for local communities.
Sentence 1: Ruaha National Park is the largest national park in Tanzania. The addition of the Usangu Game Reserve and other important wetlands to the park in 2008 increased its size to about 20,226 square kilometres (7,809 sq mi), making it the largest park in Tanzania and East Africa.
  Fact 1.0: Ruaha National Park is the largest national park in Tanzania.
  Fact 1.1: The addition of the Usangu Game Reserve and other important wetlands to Ruaha National Park in 2008 increased its size to about 20,226 square kilometres (7,809 sq mi).
  Fact 1.2: Ruaha National Park is the largest park in Tanzania and East Africa.

Retrieved items:
<item 1>
United States
The United States of America (USA), commonly known as the United States (U.S.) or America, is a federal republic composed of 50 states, a federal district, five
major self - governing territories, and various possessions. At 3.8 million square miles (9.8 million km) and with over 325 million people, the United States is
the world's third - or fourth - largest country by total area and the third-most populous. The capital is Washington, D.C., and the largest city by population
is New York City. Forty - eight states and the capital's federal district are contiguous and located in North America between Canada and Mexico. The state of
Alaska is in the northwest corner of North America, bordered by Canada to the east and across the Bering Strait from Russia to the west. The state of Hawaii is
an archipelago in the mid-Pacific Ocean. The U.S. territories are scattered about the Pacific Ocean and the Caribbean Sea, stretching across nine official time
zones. The extremely diverse geography, climate, and wildlife of the United States make it one of the world's 17 megadiverse countries.
</item 1>

<item 2>
Indroda Dinosaur and Fossil Park
The Indroda Dinosaur and Fossil Park in Ahmedabad in the state of Gujarat, India, is a park which houses the fossilized remains and the petrified eggs of the
dinosaurs. It is technically a man made fossil park and not the actual nesting grounds where the dinosaurs lived. The eggs and fossils on display here are
actually from the world's 3rd largest dinosaur fossil excavation site and 2nd largest hatchery located at Raiyoli, Balasinor, Gujarat. The Park was set up by
the Geological Survey of India and is the only dinosaur museum in the country.
</item 2>

<item 3>
Colville Lake (Northwest Territories)
Colville Lake is the 20th largest lake in Canada's Northwest Territories. The lake is located 100 km (62 mi) northwest of Great Bear Lake in the Sahtu Region.
The lake has a perimeter of 121 km (75 mi) and a net area of 416 km² (161 sq mi) and a total area of 439 km² (169 sq mi).
</item 3>

<item 4>
The Oregon Trail: Sketches of Prairie and Rocky-Mountain Life
The Oregon Trail: Sketches of Prairie and Rocky-Mountain Life (also published as The California & Oregon Trail) is a book written by Francis Parkman. It was
originally serialized in twenty-one installments in "Knickerbocker's Magazine" (1847–49) and subsequently published as a book in 1849. The book is a
first-person account of a 2-month summer tour in 1846 of the U.S. states of Nebraska, Wyoming, Colorado, and Kansas. Parkman was 23 at the time. The heart of
the book covers the three weeks Parkman spent hunting buffalo with a band of Oglala Sioux.
</item 4>

<item 5>
Great Wolf Resorts
Black Wolf Lodge was founded in 1997 by brothers Jack and Andrew ``Turk ''Waterman, the original owners of Noah's Ark water park in Wisconsin Dells, Wisconsin.
Black Wolf Lodge was purchased by The Great Lakes Company in 1999. Later that year, founders Marc Vaccaro and Bruce Neviaser changed the name to Great Wolf
Lodge and the company headquarters were established in Madison, Wisconsin. In 2001, the company built a second location in Sandusky, Ohio, and named it Great
Bear Lodge. When a third location opened in 2003, the decision was made to place all future parks under the Great Wolf Lodge banner. The name of the Ohio
location was changed to Great Wolf Lodge in 2004. The chain has since added twelve additional locations and has one in development.
</item 5>

<item 6>
Toiyabe Range
The Toiyabe Range is a mountain range in Lander and Nye counties, Nevada, United States. Most of the range is included within the Humboldt-Toiyabe National
Forest. The highest point in the range, near its southern end, is Arc Dome (11,788 feet, 3592 m), an area protected as the Arc Dome Wilderness. The highest
point in Lander County, Bunker Hill, is also located within the Toiyabe Range. The range starts in northwestern Nye County north of Tonopah, Nevada and runs
approximately 120 miles (190 km) north-northeast into southern Lander County, making it the second longest range in the state.
</item 6>

<item 7>
List of National Football League attendance figures
The National Football League is the largest live spectator sporting league in the world (excluding auto racing) in terms of average attendance. As of 2015, the
NFL averaged 68,400 live spectators per game, and 17,510,312 total for the season.
</item 7>

<item 8>
United States
The United States of America (USA), commonly known as the United States (U.S.) or America (/ əˈmɛrɪkə /), is a federal republic composed of 50 states, a federal
district, five major self - governing territories, and various possessions. Forty - eight states and the federal district are contiguous and located in North
America between Canada and Mexico. The state of Alaska is in the northwest corner of North America, bordered by Canada to the east and across the Bering Strait
from Russia to the west. The state of Hawaii is an archipelago in the mid-Pacific Ocean. The U.S. territories are scattered about the Pacific Ocean and the
Caribbean Sea, stretching across nine official time zones. The extremely diverse geography, climate and wildlife of the United States make it one of the world's
17 megadiverse countries.
</item 8>

<item 9>
List of national parks of the United States
Twenty - eight states have national parks, as do the territories of American Samoa and the United States Virgin Islands. California has the most (nine),
followed by Alaska (eight), Utah (five), and Colorado (four). The largest national park is Wrangell -- St. Elias in Alaska: at over 8 million acres (32,375 km),
it is larger than each of the nine smallest states. The next three largest parks are also in Alaska. The smallest park is Gateway Arch National Park, Missouri,
at approximately 192.83 acres (0.7804 km). The total area protected by national parks is approximately 52.2 million acres (211,000 km), for an average of 870
thousand acres (3,500 km) but a median of only 229 thousand acres (930 km).
</item 9>

<item 10>
Katavi National Park
Katavi National Park is a Tanzanian national park created in 1974 and is located in Katavi Region, Tanzania. It is a very remote park that is less frequently
visited than other Tanzanian national parks. The park is approximately in area, which makes it the third largest national park in Tanzania. The park encompasses
the Katuma River and the seasonal Lake Katavi and Lake Chada floodplains.
</item 10>

<item 11>
Mount Igikpak
Mount Igikpak is the highest peak in the Schwatka Mountains region of the Brooks Range. It is also the tallest mountain in Gates of the Arctic National Park,
located in the US state of Alaska. Some sources list the height of its summit at 8,510'. Mount Igikpak is in the south central part of the national park, very
close to the source of the Noatak River and not far from the Arrigetch Peaks.
</item 11>

<item 12>
Mariposa Grove
Mariposa Grove is a sequoia grove located near Wawona, California, United States, in the southernmost part of Yosemite National Park. It is the largest grove of
Giant Sequoias in the park, with several hundred mature examples of the tree. Two of its trees are among the 30 largest Giant Sequoias in the world. The grove
closed on July 6, 2015 for a restoration project and reopened on June 15, 2018.
</item 12>

<item 13>
Lake District
The Lake District, also known as the Lakes or Lakeland, is a mountainous region in North West England. A popular holiday destination, it is famous for its
lakes, forests and mountains (or fells) and its associations with the early 19th century writings of William Wordsworth and the other Lake Poets, Beatrix
Potter, and John Ruskin. A National Park was established in 1951 and, following a minor extension in 2016, now covers an area of approximately 2,362 square
kilometres. It was designated as a UNESCO World Heritage Site in 2017.
</item 13>

<item 14>
Portugal
Despite the fact that humans have occupied the territory of Portugal for thousands of years, something still remains of the original vegetation. In Gerês both
deciduous and coniferous forests can be found, an extremely rare worldwide mature mediterranean forest remain in some parts of the Arrábida mountain and a
subtropical laurissilva forest, dating back to the Tertiary period, covers its largest continuous area in the world in the Madeira main island. Due to the human
population decrease and rural exodus, Pyrenean oak and other local native trees are colonizing many abandoned areas. Boar, Iberian red deer, roe deer, Iberian
wild goat, for example, are reported to be expanding greatly, during the last decades. Boars were found recently roaming at night inside large urban areas, like
in Setubal.
</item 14>

<item 15>
Downing Park (Newburgh, New York)
Downing Park is the largest of several public parks in the city of Newburgh, New York, United States. The park was designed in the late 19th century by
Frederick Law Olmsted and Calvert Vaux, who gave the design to the city on the condition it would be named after their mentor, Andrew Jackson Downing, a
Newburgh native who had died in a steamboat accident on the Hudson River in 1852.
</item 15>

<item 16>
Hunting
Unarmed fox hunting on horseback with hounds is the type of hunting most closely associated with the United Kingdom; in fact, "hunting" without qualification
implies fox hunting. What in other countries is called "hunting" is called "shooting" (birds) or "stalking" (deer) in Britain. Originally a form of vermin
control to protect livestock, fox hunting became a popular social activity for newly wealthy upper classes in Victorian times and a traditional rural activity
for riders and foot followers alike. Similar to fox hunting in many ways is the chasing of hares with hounds. Pairs of Sight hounds (or long-dogs), such as
greyhounds, may be used to pursue a hare in coursing, where the greyhounds are marked as to their skill in coursing the hare (but are not intended to actually
catch it), or the hare may be pursued with scent hounds such as beagles or harriers. Other sorts of foxhounds may also be used for hunting stags (deer) or mink.
Deer stalking with rifles is carried out on foot without hounds, using stealth.
</item 16>

<item 17>
Cassamata Hill National Park
Cassamata Hill National Park is a protected area of the Philippines located in the municipality of Bangued, Abra in the Cordillera Administrative Region. The
park covers an area of 57 hectares (140 acres) and was declared a protected area in 1974.
</item 17>

<item 18>
New England
The states of New England have a combined area of 71,991.8 square miles (186,458 km), making the region slightly larger than the state of Washington and larger
than England. Maine alone constitutes nearly one - half of the total area of New England, yet is only the 39th - largest state, slightly smaller than Indiana.
The remaining states are among the smallest in the U.S., including the smallest state -- Rhode Island.
</item 18>

<item 19>
Mount Royal National Park
The Mount Royal National Park is a protected national park located in the Hunter region of New South Wales, Australia. Gazetted in 1997, the park is situated
approximately north of Sydney.
</item 19>

<item 20>
National parks and nature reserves of Israel
National parks of Israel are declared historic sites or nature reserves, which are mostly operated and maintained by the National Nature and Parks Authority. As
of 2015, Israel maintains more than 400 nature reserves that protect 2,500 species of indigenous wild plants, 20 species of fish, 400 species of birds and 70
species of mammals.
</item 20>

<item 21>
Woodchuck Lodge
Woodchuck Lodge, also known as John Burroughs Memorial State Historic Site is in Roxbury in the western Catskills of Delaware County, New York, was a summertime
home of naturalist John Burroughs. He is buried here, at the foot of a rock on which he played as a child. From the gravesite one has a panoramic view of
mountains.
</item 21>

<item 22>
Yala National Park
Yala (යාල) National Park is the most visited and second largest national park in Sri Lanka, bordering the Indian Ocean. The park consists of five blocks, two of
which are now open to the public, and also adjoining parks. The blocks have individual names such as, Ruhuna National Park (Block 1), and Kumana National Park
or 'Yala East' for the adjoining area. It is situated in the southeast region of the country, and lies in Southern Province and Uva Province. The park covers
979 square kilometres (378 sq mi) and is located about 300 kilometres (190 mi) from Colombo. Yala was designated as a wildlife sanctuary in 1900, and, along
with Wilpattu was one of the first two national parks in Sri Lanka, having been designated in 1938. The park is best known for its variety of wild animals. It
is important for the conservation of Sri Lankan elephants, Sri Lankan leopards and aquatic birds.
</item 22>

<item 23>
Montana
Montana i/mɒnˈtænə/ is a state in the Western region of the United States. The state's name is derived from the Spanish word montaña (mountain). Montana has
several nicknames, although none official, including "Big Sky Country" and "The Treasure State", and slogans that include "Land of the Shining Mountains" and
more recently "The Last Best Place". Montana is ranked 4th in size, but 44th in population and 48th in population density of the 50 United States. The western
third of Montana contains numerous mountain ranges. Smaller island ranges are found throughout the state. In total, 77 named ranges are part of the Rocky
Mountains.
</item 23>

<item 24>
Pine Mountain State Resort Park
Pine Mountain State Resort Park is a Kentucky state park located in Bell County, Kentucky, United States. The park opened in 1924 as Kentucky's first state
park. Each spring, the park hosts the annual Kentucky Mountain Laurel Festival, as it has since 1933. A portion of the park is also a legally dedicated nature
preserve by the Office of Kentucky Nature Preserves.
</item 24>

<item 25>
PK Park
PK Park is named after former Oregon athletic director Pat Kilkenny, whose donations helped to fund the stadium. Designed by sport architect DLR Group, PK Park
has 3,000 fixed seats in the main seating bowl and a total capacity of 4,000 spectators. Fan amenities include a video board, landscaped areas for hospitality,
a tiered party plaza called "Fowl Territory", a picnic plaza, and eight upper level suites. It is located just east of Autzen Stadium; the baseball park was
built on the northeast section of the football stadium's parking lot.
</item 25>

<item 26>
Northwest Territories
Located in northern Canada, the territory borders Canada's two other territories, Yukon to the west and Nunavut to the east, as well as three provinces: British
Columbia to the southwest, and Alberta and Saskatchewan to the south. It possibly meets Manitoba at a quadripoint to the extreme southeast, though surveys have
not been completed. It has a land area of 1,183,085 km2 (456,792 sq mi).Geographical features include Great Bear Lake, the largest lake entirely within Canada,
and Great Slave Lake, the deepest body of water in North America at 614 m (2,014 ft), as well as the Mackenzie River and the canyons of the Nahanni National
Park Reserve, a national park and UNESCO World Heritage Site. Territorial islands in the Canadian Arctic Archipelago include Banks Island, Borden Island, Prince
Patrick Island, and parts of Victoria Island and Melville Island. Its highest point is Mount Nirvana near the border with Yukon at an elevation of 2,773 m
(9,098 ft).
</item 26>

<item 27>
Tennessee
In 2013 tourism within the state from local citizens accounted for 39.9% of tourists, the second highest originating location for tourists to Tennessee is the
state of Georgia, accounting for 8.4% of tourists.:17 Forty-four percent of stays in the state were "day trips", 25% stayed one night, 15% stayed two nights,
and 11% stayed 4 or more nights. The average stay was 2.16 nights, compared to 2.03 nights for the US as a whole.:40 The average person spent $118 per day: 29%
on transportation, 24% on food, 17% on accommodation, and 28% on shopping and entertainment.:44
</item 27>

<item 28>
Amazon rainforest
As indigenous territories continue to be destroyed by deforestation and ecocide, such as in the Peruvian Amazon indigenous peoples' rainforest communities
continue to disappear, while others, like the Urarina continue to struggle to fight for their cultural survival and the fate of their forested territories.
Meanwhile, the relationship between non-human primates in the subsistence and symbolism of indigenous lowland South American peoples has gained increased
attention, as have ethno-biology and community-based conservation efforts.
</item 28>

<item 29>
Canada–United States border
The Canada -- United States border (French: Frontière entre le Canada et les États - Unis), officially known as the International Boundary, is the longest
international border in the world between two countries. It is shared between Canada and the United States, the second - and fourth - largest countries by area,
respectively. The terrestrial boundary (including portions of maritime boundaries in the Great Lakes, and on the Atlantic, Pacific, and Arctic coasts) is 8,891
kilometres (5,525 mi) long, of which 2,475 kilometres (1,538 mi) is Canada's border with Alaska. Eight Canadian provinces and territories (Yukon, British
Columbia, Alberta, Saskatchewan, Manitoba, Ontario, Quebec, and New Brunswick), and thirteen U.S. states (Alaska, Washington, Idaho, Montana, North Dakota,
Minnesota, Michigan, Ohio, Pennsylvania, New York, Vermont, New Hampshire, and Maine) are located along the border.
</item 29>

<item 30>
New York (state)
New York covers 54,555 square miles (141,300 km) and ranks as the 27th largest state by size. The highest elevation in New York is Mount Marcy in the
Adirondacks, at 5,344 feet (1,629 meters) above sea level; while the state's lowest point is at sea level, on the Atlantic Ocean.
</item 30>

<item 31>
Nam Nao National Park
Nam Nao National Park is a protected area in Nam Nao District, Phetchabun Province in northern Thailand. It is east of Lom Sak District.
</item 31>

<item 32>
Bedard Aspen Provincial Park
Bedard Aspen Provincial Park is a provincial park in British Columbia, Canada, located in the Cornwall Hills to the west of Cache Creek-Ashcroft in that
province's Thompson Country region. The valley of Hat Creek is to its west.
</item 32>

<item 33>
Arenal Volcano Emergency Forest Reserve
Arenal Volcano Emergency Forest Reserve is a Forest Reserve, part of the Arenal Huetar Norte Conservation Area, in the northern part of Costa Rica in the
emergency zone of the Arenal Volcano. It was created in 1972 covering an area of forest, and there are no public facilities at the reserve.
</item 33>

<item 34>
Elk Point, South Dakota
As of the census of 2010, there were 1,963 people, 770 households, and 505 families residing in the city. The population density was 1,443.4 inhabitants per
square mile (557.3/km2). There were 830 housing units at an average density of 610.3 per square mile (235.6/km2). The racial makeup of the city was 97.0% White,
0.3% African American, 0.6% Native American, 0.2% Asian, 0.8% from other races, and 1.2% from two or more races. Hispanic or Latino of any race were 1.5% of the
population.
</item 34>

<item 35>
Eritrea
It is estimated that there are around 100 elephants left in Eritrea, the most northerly of East Africa's elephants. The endangered African wild dog (Lycaon
pictus) was previously found in Eritrea, but is now deemed extirpated from the entire country. In Gash Barka, deadly snakes like saw-scaled viper are common.
Puff adder and red spitting cobra are widespread and can be found even in the highlands.In the coastal areas marine species that are common include dolphin,
dugong, whale shark, turtles, marlin/swordfish, and manta ray.
</item 35>

<item 36>
Joe Wheeler State Park
Joe Wheeler State Park is a state-owned, public recreation area with resort features located on Wheeler Lake, an impoundment of the Tennessee River in northwest
Alabama. The state park contains of land in three separate parcels and adjoins the Tennessee Valley Authority's Wheeler Dam.
</item 36>

<item 37>
Mount Ginini
The summit of the mountain is located within the ACT, and is the third highest mountain in the Territory. The ACT portion of the mountain is located in Bimberi
Nature Reserve and Namadgi National Park and the NSW portion in Kosciuszko National Park. It is often climbed by bushwalkers from Corin Dam, as it is a few
hours' hike. The mountain is close to the Ginini Flats Wetlands Ramsar Site.
</item 37>

<item 38>
Eritrea
Lions are said to inhabit the mountains of the Gash-Barka Region. There is also a small population of elephants that roam in some parts of the country. Dik-diks
can also be found in many areas. The endangered African wild ass can be seen in Denakalia Region. Other local wildlife include bushbucks, duikers, greater
kudus, klipspringers, African leopards, oryxs and crocodiles., The spotted hyena is widespread and fairly common. Between 1955 and 2001 there were no reported
sightings of elephant herds, and they are thought to have fallen victim to the war of independence. In December 2001 a herd of about 30, including 10 juveniles,
was observed in the vicinity of the Gash River. The elephants seemed to have formed a symbiotic relationship with olive baboons, with the baboons using the
water holes dug by the elephants, while the elephants use the tree-top baboons as an early warning system.
</item 38>

<item 39>
The Lord of the Rings (film series)
Considered to be one of the biggest and most ambitious film projects ever undertaken, with an overall budget of $281 million (some sources say $310 - $330
million), the entire project took eight years, with the filming for all three films done simultaneously and entirely in New Zealand, Jackson's native country.
Each film in the series also had special extended editions released on DVD a year after their respective theatrical releases. While the films follow the book's
general storyline, they do omit some of the novel's plot elements and include some additions to and deviations from the source material.
</item 39>

<item 40>
Hunting
A variety of industries benefit from hunting and support hunting on economic grounds. In Tanzania, it is estimated that a safari hunter spends fifty to one
hundred times that of the average ecotourist. While the average photo tourist may seek luxury accommodation, the average safari hunter generally stays in tented
camps. Safari hunters are also more likely to use remote areas, uninviting to the typical ecotourist. Advocates argue that these hunters allow for anti-poaching
activities and revenue for local communities.[citation needed]
</item 40>

<item 41>
California mule deer
Rutting season occurs in autumn when the does come into estrus for a period lasting only several days. Males exhibit aggressive behavior in competing for mates.
Does begin estrus again if they do not become pregnant. The gestation period is about 200 days, with fawns arriving in the spring; the young remain with mothers
throughout the summer and are weaned in the autumn. The buck's antlers fall off in the winter, and commence growing once more in spring in anticipation of next
autumn's rut.
</item 41>

<item 42>
Thousand Islands National Park
Thousand Islands National Park (established 1904), formerly known as the St. Lawrence Islands National Park, is located on the 1000 Islands Parkway in the
Thousand Islands Region of the Saint Lawrence River. The islands are actually the worn-down tops of ancient mountains. This region, the Frontenac Axis, connects
the Canadian Shield from Algonquin Park in Ontario to the Adirondack Mountains in New York.
</item 42>

<item 43>
Jackpine Remnant Provincial Park
Jackpine Remnant Provincial Park is a provincial park in British Columbia, Canada, in the area of the community of Fort Nelson. The park, which is in area,
protects one of the few remaining jackpine stands in the Fort Nelson area. The park is near the crossing of BC Highway 77 (Fort Nelson-Fort Simpson, Northwest
Territories highway) over the Fort Nelson River, northwest of the town.
</item 43>

<item 44>
Endangered Species Act of 1973
It authorized the Secretary of the Interior to list endangered domestic fish and wildlife and allowed the United States Fish and Wildlife Service to spend up to
$15 million per year to buy habitats for listed species. It also directed federal land agencies to preserve habitat on their lands. The Act also consolidated
and even expanded authority for the Secretary of the Interior to manage and administer the National Wildlife Refuge System. Other public agencies were
encouraged, but not required, to protect species. The act did not address the commerce in endangered species and parts.
</item 44>

<item 45>
Boston
Boston Common, located near the Financial District and Beacon Hill, is the oldest public park in the United States. Along with the adjacent Boston Public
Garden, it is part of the Emerald Necklace, a string of parks designed by Frederick Law Olmsted to encircle the city. The Emerald Necklace includes Jamaica
Pond, Boston's largest body of freshwater, and Franklin Park, the city's largest park and home of the Franklin Park Zoo. Another major park is the Esplanade,
located along the banks of the Charles River. The Hatch Shell, an outdoor concert venue, is located adjacent to the Charles River Esplanade. Other parks are
scattered throughout the city, with the major parks and beaches located near Castle Island; in Charlestown; and along the Dorchester, South Boston, and East
Boston shorelines.
</item 45>

<item 46>
Lake District
It is located entirely within the county of Cumbria, and all the land in England higher than 3,000 feet (910 m) above sea level lies within the National Park,
including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, respectively Wast Water and
Windermere.
</item 46>

<item 47>
Economy of the United States
The nation's economy is fueled by abundant natural resources, a well - developed infrastructure, and high productivity. It has the second - highest total -
estimated value of natural resources, valued at $45 trillion in 2016. Americans have the highest average household and employee income among OECD nations, and
in 2010, they had the fourth - highest median household income, down from second - highest in 2007. The United States has held the world's largest national
economy (not including colonial empires) since at least the 1890s. It is the world's third - largest producer of oil and natural gas. In 2016, it was the
world's largest trading nation as well as its second - largest manufacturer, representing a fifth of the global manufacturing output. The U.S. also has both the
largest economy and the largest industrial sector, at 2005 prices according to the UNCTAD. The U.S. not only has the largest internal market for goods, but also
dominates the trade in services. U.S. total trade amounted to $4.92 trillion in 2016. Of the world's 500 largest companies, 134 are headquartered in the US.
</item 47>

<item 48>
Portugal
Boars were found recently roaming at night inside large urban areas, like in Setubal. Protected areas of Portugal include one national park (Portuguese: Parque
Nacional), 12 natural parks (Portuguese: Parque Natural), nine natural reserves (Portuguese: Reserva Natural), five natural monuments (Portuguese: Monumento
Natural), and seven protected landscapes (Portuguese: Paisagem Protegida), which include the Parque Nacional da Peneda-Gerês, the Parque Natural da Serra da
Estrela and the Paul d'Arzila.
</item 48>

<item 49>
Tonto Natural Bridge
Tonto Natural Bridge is a natural arch in Arizona, United States, that is believed to be the largest natural travertine bridge in the world. The area
surrounding the bridge has been made into a state park called Tonto Natural Bridge State Park, which is located off State Route 87, just north of Payson. Tonto
Natural Bridge stands over a tunnel that measures at its widest point and reaches a height of .
</item 49>

<item 50>
List of U.S. states and territories by elevation
Which state or territory is ``highest ''and`` lowest'' is determined by the definition of ``high ''and`` low''. For instance, Alaska could be regarded as the
highest state because Denali, at 20,310 feet (6,190.5 m), is the highest point in the United States. However, Colorado, with the highest mean elevation of any
state as well as the highest low point, could also be considered a candidate for ``highest state ''. Determining which state is`` lowest'' is equally
problematic. California contains the Badwater Basin in Death Valley, at 279 feet (85 m) below sea level, the lowest point in the United States; while Florida
has the lowest high point, and Delaware has the lowest mean elevation. Florida is also the flattest state, with the smallest difference between its highest and
lowest points.
</item 50>

<item 51>
Montana
Montana contains thousands of named rivers and creeks, 450 miles (720 km) of which are known for "blue-ribbon" trout fishing. Montana's water resources provide
for recreation, hydropower, crop and forage irrigation, mining, and water for human consumption. Montana is one of few geographic areas in the world whose
rivers form parts of three major watersheds (i.e. where two continental divides intersect). Its rivers feed the Pacific Ocean, the Gulf of Mexico, and Hudson
Bay. The watersheds divide at Triple Divide Peak in Glacier National Park.
</item 51>

<item 52>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is 1,243 miles (2,000 km) long, and its largest tributary is the Snake River. Its drainage basin is roughly the size
of France and extends into seven US states and a Canadian province. The fourth - largest river in the United States by volume, the Columbia has the greatest
flow of any North American river entering the Pacific.
</item 52>

<item 53>
Nemadji State Forest
The Nemadji State Forest is a state forest located primarily in Pine County, Minnesota. A small portion of the forest extends into neighboring Carlton County.
The eastern perimeter of the forest borders the state of Wisconsin. It is managed by the Minnesota Department of Natural Resources. Gray wolves, white-tailed
deer, and eagles are present in the forest.
</item 53>

<item 54>
Geography of the United States
In central portions of the U.S., tornadoes are more common than anywhere else on Earth and touch down most commonly in the spring and summer. Deadly and
destructive hurricanes occur almost every year along the Atlantic seaboard and the Gulf of Mexico. The Appalachian region and the Midwest experience the worst
floods, though virtually no area in the U.S. is immune to flooding. The Southwest has the worst droughts; one is thought to have lasted over 500 years and to
have hurt Ancestral Pueblo peoples. The West is affected by large wildfires each year.
</item 54>

<item 55>
Rivers of Fire and Ice
Rivers of Fire and Ice, or African Safari as it was alternately titled, is a Crown International Pictures 1969 motion picture filmed in documentary format.
Directed, written and produced by wildlife photographer Ron Shanin, the film is an account of a safari through "wildest" Africa and explores Africa's diversity
ranging from scorching deserts to the frozen heights of Mt. Kilimanjaro, and the life of the continent's inhabitants. The movie culminates with the eruption of
Mt Kilimanjaro.
</item 55>

<item 56>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 56>

<item 57>
Congaree National Park
Congaree National Park is a American national park in central South Carolina. The park received its official designation in 2003 as the culmination of a
grassroots campaign that began in 1969. The park preserves the largest tract of old growth bottomland hardwood forest left in the United States. The lush trees
growing in its floodplain forest are some of the tallest in the eastern United States, forming one of the highest temperate deciduous forest canopies remaining
in the world. The Congaree River flows through the park. About are designated as a wilderness area.
</item 57>

<item 58>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 58>

<item 59>
Anahuac National Wildlife Refuge
The Anahuac National Wildlife Refuge (NWR) is a wildlife conservation area along the coast of Texas (USA), west of the town of High Island, Texas. It borders
East Bay, part of the Galveston Bay complex, behind Bolivar Peninsula at the Gulf of Mexico.
</item 59>

<item 60>
Amazon rainforest
Wet tropical forests are the most species-rich biome, and tropical forests in the Americas are consistently more species rich than the wet forests in Africa and
Asia. As the largest tract of tropical rainforest in the Americas, the Amazonian rainforests have unparalleled biodiversity. One in ten known species in the
world lives in the Amazon rainforest. This constitutes the largest collection of living plants and animal species in the world.
</item 60>

<item 61>
Orenco Woods Nature Park
Orenco Woods Nature Park is a park located in Hillsboro, Oregon, United States. The site was formerly nine-hole Orenco Woods Golf Course in the Orenco
neighborhood owned by the Hillsboro Elks. The eastern edge is bounded by Cornelius Pass Road and the tracks for the MAX Blue Line form the northern boundary.
Rock Creek flows through the site between Orchard Park upstream and Noble Woods Park downstream, with the Rock Creek Trail planned to connect all three parks.
</item 61>

<item 62>
Mount Miller
Mount Miller is an isolated peak of the Saint Elias Mountains in Alaska, United States. It is notable for its position among spectacular icefields, its distance
from any inhabited place, and its large rise above local terrain. It is over 65 miles (110 km) from McCarthy, the nearest habitation, and over 105 miles
(170 km) away from Yakutat, the nearest significant town. Exemplifying the size of the mountain, the south flank rises 9000 feet (2743 m) above the Duktoth
River valley to the south in approximately 9 horizontal miles (14.5 km).
</item 62>

<item 63>
Endangered Species Act of 1973
The question to be answered is whether a listed species will be harmed by the action and, if so, how the harm can be minimized. If harm cannot be avoided, the
project agency can seek an exemption from the Endangered Species Committee, an ad hoc panel composed of members from the executive branch and at least one
appointee from the state where the project is to occur. Five of the seven committee members must vote for the exemption to allow taking (to harass, harm,
pursue, hunt, shoot, wound, kill, trap, capture, or collect, or significant habitat modification, or to attempt to engage in any such conduct) of listed
species.
</item 63>

<item 64>
Tourism in Nepal
Mount Everest, the highest mountain peak in the world, is located in Nepal. Mountaineering and other types of adventure tourism and ecotourism are important
attractions for visitors. The world heritage site Lumbini, birthplace of Gautama Buddha, is located in the south of the West region of Nepal (which despite the
name is located in the centre of the country) and there are other important religious pilgrimage sites throughout the country. The tourist industry is seen as a
way to alleviate poverty and achieve greater social equity in the country. Tourism brings $471 ma year to Nepal.
</item 64>

<item 65>
Canada–United States border
The Canada -- United States border (French: Frontière entre le Canada et les États - Unis), officially known as the International Boundary (French: Frontière
internationale), is the longest international border in the world between two countries. It is shared between Canada and the United States, the second - and
fourth - largest countries by area, respectively. The terrestrial boundary (including portions of maritime boundaries in the Great Lakes, and on the Atlantic,
Pacific, and Arctic coasts) is 8,891 kilometres (5,525 mi) long, of which 2,475 kilometres (1,538 mi) is Canada's border with Alaska. Eight Canadian provinces
and territories (Yukon, British Columbia, Alberta, Saskatchewan, Manitoba, Ontario, Quebec, and New Brunswick), and thirteen U.S. states (Alaska, Washington,
Idaho, Montana, North Dakota, Minnesota, Michigan, Ohio, Pennsylvania, New York, Vermont, New Hampshire, and Maine) are located along the border.
</item 65>

<item 66>
Ruaha National Park
Ruaha National Park is the largest national park in Tanzania. The addition of the Usangu Game Reserve and other important wetlands to the park in 2008 increased
its size to about 20,226 square kilometres (7,809 sq mi), making it the largest park in Tanzania and East Africa.
</item 66>

<item 67>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 67>

<item 68>
New York City
In its 2013 ParkScore ranking, The Trust for Public Land reported that the park system in New York City was the second best park system among the 50 most
populous U.S. cities, behind the park system of Minneapolis. ParkScore ranks urban park systems by a formula that analyzes median park size, park acres as
percent of city area, the percent of city residents within a half-mile of a park, spending of park services per resident, and the number of playgrounds per
10,000 residents.
</item 68>

<item 69>
Gir National Park
Among the smaller mammals, porcupine and hare are common, but the pangolin is rare. The reptiles are represented by the mugger crocodile, tortoise and monitor
lizard which inhabit the sanctuary's bodies of water. Snakes are found in the bush and forest. Pythons are sighted at times along the stream banks. Gir has been
used by the Gujarat State Forest Department which formed the Indian Crocodile Conservation Project in 1977 and released close to 1000 marsh crocodiles into Lake
Kamaleshwar and other small bodies of water in and around Gir.
</item 69>

<item 70>
Walt Disney World
The Walt Disney World Resort, commonly known as Walt Disney World, or often just as Disney World, is an entertainment complex in Bay Lake and Lake Buena Vista,
Florida, near Orlando and Kissimmee, Florida. Opened on October 1, 1971, the resort is owned and operated by Walt Disney Parks, Experiences and Consumer
Products, a division of The Walt Disney Company. It was initially operated by Walt Disney World Company. The property covers 27,258 acres (43 sq mi; 110 km),
featuring four theme parks, two water parks, twenty - seven themed resort hotels, nine non-Disney hotels, several golf courses, a camping resort, and other
entertainment venues, including the outdoor shopping center Disney Springs.
</item 70>

<item 71>
Sam Houston National Forest
The Sam Houston National Forest, one of four National Forests in Texas, is located 50 miles north of Houston. The forest is administered together with the other
three United States National Forests and two National Grasslands located entirely in Texas, from common offices in Lufkin, Texas. The units include Angelina,
Davy Crockett, Sabine, and Sam Houston National Forests, plus Caddo National Grassland and Lyndon B. Johnson National Grassland. There are local ranger district
offices located in New Waverly.
</item 71>

<item 72>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 72>

<item 73>
Holly Springs National Forest
The Holly Springs National Forest (HSNF) was established by the United States Forest Service on June 15, 1936 during the tenure of United States Department of
Agriculture Chief Forester Ferdinand A. Silcox. That same year, it was combined administratively with the Bienville, De Soto and Homochitto national forests,
known collectively as "National Forests in Mississippi." The Holly Springs Ranger District controls of Forest Service land, interspersed with of privately owned
properties, within the national forest's proclamation zone.
</item 73>

<item 74>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is long, and its largest tributary is the Snake River. Its drainage basin is roughly the size of France and extends
into seven US states and a Canadian province. The fourth-largest river in the United States by volume, the Columbia has the greatest flow of any North American
river entering the Pacific.
</item 74>

<item 75>
Mexico City
The Greater Mexico City has a gross domestic product (GDP) of US$411 billion in 2011, making Mexico City urban agglomeration one of the economically largest
metropolitan areas in the world. The city was responsible for generating 15.8% of Mexico's Gross Domestic Product and the metropolitan area accounted for about
22% of total national GDP. As a stand-alone country, in 2013, Mexico City would be the fifth-largest economy in Latin America—five times as large as Costa
Rica's and about the same size as Peru's.
</item 75>

<item 76>
Nairobi
Nairobi (/ naɪˈroʊbi /; locally (naɪˈroːbi)) is the capital and largest city of Kenya. The name comes from the Maasai phrase Enkare Nairobi, which translates to
``cool water '', a reference to the Nairobi River which flows through the city. The city proper has a population of 3,138,369, while the metropolitan area has a
population of 6,547,547. The city is popularly referred to as the Green City in the Sun. Nairobi is famous for being the only city in the world that hosts a
national park, the Nairobi national Park.
</item 76>

<item 77>
State fair
The largest attendance at a state fair in the USA is in Texas attracting an estimated 2,000,000 people annually. The largest average per day attendance is at
the Minnesota State Fair averaging just under 200,000 people per day.
</item 77>

<item 78>
Kissimmee Prairie Preserve State Park
Kissimmee Prairie Preserve State Park is a Florida state park, located approximately 25 miles north of Okeechobee, off US 441.
</item 78>

<item 79>
Nay Aug Park
Nay Aug Park is the largest park in Scranton, Pennsylvania, United States. An amusement park on the site closed in the 1990s, but a small amusement area still
operates near the swimming pool complex. The park also houses the Nay Aug Gorge, the Everhart Museum, and two Olympic-sized swimming pools. At one time it also
had a zoo.
</item 79>

<item 80>
Mississippi River
The Mississippi River has the world's fourth - largest drainage basin (``watershed ''or`` catchment''). The basin covers more than 1,245,000 square miles
(3,220,000 km), including all or parts of 31 U.S. states and two Canadian provinces. The drainage basin empties into the Gulf of Mexico, part of the Atlantic
Ocean. The total catchment of the Mississippi River covers nearly 40% of the landmass of the continental United States. The highest point within the watershed
is also the highest point of the Rocky Mountains, Mount Elbert at 14,440 feet (4,400 m).
</item 80>

<item 81>
Walker Peak
Walker Peak is a sharp peak in Antarctica, 1,495 m, marking the southwest extremity of Dufek Massif, Pensacola Mountains. It was mapped by the United States
Geological Survey (USGS) from surveys and U.S. Navy air photos from 1956-66. It was named by the Advisory Committee on Antarctic Names (US-ACAN) for Paul T.
Walker, a glaciologist at Ellsworth Station and a member of the first party to visit Dufek Massif in December 1957.
</item 81>

<item 82>
Lake Superior
Lake Superior is the largest of the Great Lakes of North America. The lake is shared by the Canadian province of Ontario to the north, the US state of Minnesota
to the west, and Wisconsin and the Upper Peninsula of Michigan to the south. It is generally considered the largest freshwater lake in the world by surface
area. It is the world's third - largest freshwater lake by volume and the largest by volume in North America. The furthest north and west of the Great Lakes
chain, Superior has the highest elevation and drains into the St. Mary's River.
</item 82>

<item 83>
Clayton Lake State Park
Visitor activities include picnicking, camping, and fishing at the lake, as well as viewing one of the most extensive dinosaur trackways in North America.
Clayton Lake was created by the New Mexico Department of Game and Fish in 1955 as a fishing lake and winter waterfowl resting area.
</item 83>

<item 84>
Gates of the Arctic National Park and Preserve
Gates of the Arctic National Park and Preserve is a U.S. National Park in Alaska. It is the northernmost national park in the U.S. (the entirety of the park
lies north of the Arctic Circle) and the second largest at 8,472,506 acres (3,428,702 ha) (34,287 km2), slightly larger in area than Belgium. The park consists
primarily of portions of the Brooks Range of mountains. It was first protected as a U.S. National Monument on December 1, 1978, before becoming a national park
and preserve two years later in 1980 upon passage of the Alaska National Interest Lands Conservation Act. A large part of the park is protected in the Gates of
the Arctic Wilderness which covers 7,167,192 acres (2,900,460 ha). The wilderness area adjoins the Noatak Wilderness Area and together they form the largest
contiguous wilderness in the United States.
</item 84>

<item 85>
Yabakei
The gorge of is a nationally designated Place of Scenic Beauty spanning the municipalities of Kusu and Nakatsu in Ōita Prefecture, Japan. Located within
Yaba-Hita-Hikosan Quasi-National Park, it was selected as one of the 100 Landscapes of Japan during the Shōwa era.
</item 85>

<item 86>
Elephant Butte, New Mexico
Elephant Butte is a city in Sierra County, New Mexico, United States, near Elephant Butte Reservoir and State Park. The population was 1,390 at the 2000 census.
</item 86>

<item 87>
When Dinosaurs Roamed America
When Dinosaurs Roamed America (shortened to When Dinosaurs Roamed outside of the U.S.) is a two-hour American television program (produced in the style of a
traditional nature documentary) that first aired on the Discovery Channel on July 15, 2001. The show features the reign of the dinosaurs in America over the
course of more than 160 million years, through five different segments, each with their own variety of flora and fauna. Unlike "Walking with Dinosaurs", the
show's creatures are almost entirely composed of computer-generated imagery, and is also one of the first documentaries to depict dromaeosaurs and
therizinosaurs with nearly full coats of feathers.
</item 87>

<item 88>
Mexico City
The Papalote children's museum, which houses the world's largest dome screen, is located in the wooded park of Chapultepec, near the Museo Tecnológico, and La
Feria amusement park. The theme park Six Flags México (the largest amusement park in Latin America) is located in the Ajusco neighborhood, in Tlalpan borough,
southern Mexico City. During the winter, the main square of the Zócalo is transformed into a gigantic ice skating rink, which is said to be the largest in the
world behind that of Moscow's Red Square.
</item 88>

<item 89>
Montana
Of Montana's 20 largest cities, Polson (15.7 percent), Havre (13.0 percent), Great Falls (5.0 percent), Billings (4.4 percent), and Anaconda (3.1 percent) had
the greatest percentage of Native American residents in 2010. Billings (4,619), Great Falls (2,942), Missoula (1,838), Havre (1,210), and Polson (706) have the
most Native Americans living there. The state's seven reservations include more than twelve distinct Native American ethnolinguistic groups.
</item 89>

<item 90>
Labanoras Regional Park
Labanoras Regional Park, established in 1992, is located 80 kilometers northeast of Lithuania's capital, Vilnius. Covering 553 hectares, it is the largest
regional park in the country.
</item 90>

<item 91>
Pima County Natural Resources, Parks and Recreation
Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation
offerings within Pima County including Tucson, AZ.
</item 91>

<item 92>
Montana
Montana has a larger Native American population numerically and percentage-wise than most U.S. states. Although the state ranked 45th in population (according
to the 2010 U.S. Census), it ranked 19th in total native people population. Native people constituted 6.5 percent of the state's total population, the sixth
highest percentage of all 50 states. Montana has three counties in which Native Americans are a majority: Big Horn, Glacier, and Roosevelt. Other counties with
large Native American populations include Blaine, Cascade, Hill, Missoula, and Yellowstone counties. The state's Native American population grew by 27.9 percent
between 1980 and 1990 (at a time when Montana's entire population rose just 1.6 percent), and by 18.5 percent between 2000 and 2010. As of 2009, almost
two-thirds of Native Americans in the state live in urban areas.
</item 92>

<item 93>
Tiger reserves of India
There are 50 tiger reserves in India which are governed by Project Tiger which is administrated by the National Tiger Conservation Authority (NTCA). India is
home to 70 percent of tigers in the world. In 2006, there were 1,411 tigers which increased to 1,706 in 2010 and 2,226 in 2014. The total number of wild tigers
has risen to 3,890 in 2016 according to World Wildlife Fund and Global Tiger Forum.
</item 93>

<item 94>
Dakota National Forest
Dakota National Forest was established in North Dakota by the U.S. Forest Service on November 24, 1908 with near Ranger as an experimental forest. On July 30,
1917 it was abolished.
</item 94>

<item 95>
Pennsylvania
Pennsylvania is the 33rd - largest state by area, and the 6th-most populous state according to the last official US census count in 2010. It is the 9th-most
densely populated of the 50 states. Pennsylvania's two most populous cities are Philadelphia (1,567,872), and Pittsburgh (303,625). The state capital and its
10th largest city is Harrisburg. Pennsylvania has 140 miles (225 km) of waterfront along Lake Erie and the Delaware Estuary.
</item 95>

<item 96>
West Coast of the United States
As of the 2010 Census, the estimated population of the Census Bureau's Pacific Region was approximately 47.8 million (56.9 million if Nevada and Arizona are
included) -- about 15.3% (18.2% with Nevada and Arizona) of US population. The largest city on the west coast of the United States is Los Angeles.
</item 96>

<item 97>
Guadalupe Peak
Guadalupe Peak, also known as Signal Peak, is the highest natural point in Texas, with an elevation of above sea level. It is located in Guadalupe Mountains
National Park, and is part of the Guadalupe Mountains range in southeastern New Mexico and West Texas. The mountain is about east of El Paso and about southwest
of Carlsbad, New Mexico. The peak rises more than above the arid floor of the Chihuahuan Desert.
</item 97>

<item 98>
Canada
Canada (/ ˈkænədə / (listen); French: (kanadɑ)) is a country in the northern part of North America. Its ten provinces and three territories extend from the
Atlantic to the Pacific and northward into the Arctic Ocean, covering 9.98 million square kilometres (3.85 million square miles), making it the world's second -
largest country by total area and the fourth - largest country by land area. Canada's southern border with the United States is the world's longest bi-national
land border. The majority of the country has a cold or severely cold winter climate, but southerly areas are warm in summer. Canada is sparsely populated, the
majority of its land territory being dominated by forest and tundra and the Rocky Mountains. It is highly urbanized with 82 per cent of the 35.15 million people
concentrated in large and medium - sized cities, many near the southern border. Its capital is Ottawa, and its five largest metropolitan areas are Toronto,
Montreal, Vancouver, Calgary and Ottawa.
</item 98>

<item 99>
Lake District
The Lake District is located entirely within the county of Cumbria. All the land in England higher than 3,000 feet (914 m) above sea level lies within the
National Park, including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, Wast Water and
Windermere.
</item 99>

<item 100>
Six Flags Magic Mountain
With 19 roller coasters, Six Flags Magic Mountain holds the world record for most roller coasters in an amusement park. In 2015, the park had an estimated 3.3
million visitors ranking it seventeenth in attendance in North America.
</item 100>
=== END ITEM id=51305d5424da788f ===
