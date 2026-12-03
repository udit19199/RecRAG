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

=== ITEM id=9451c1bb61ef8c82 ===
Gold sentences and facts:
Sentence 0: Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College. While attending college, she entered the publishing industry at 19 as an intern for the magazine "High Times". She later returned to "High Times", serving as the magazine's managing editor until 2001 and then again from March 2006 to January 2007. From 2014–2016, Tsarfin was"High Times"' director of digital media.
  Fact 0.0: Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College.
  Fact 0.1: While attending college, Zena Tsarfin entered the publishing industry at 19 as an intern for the magazine 'High Times'.
  Fact 0.2: Zena Tsarfin later returned to 'High Times'.
  Fact 0.3: Zena Tsarfin served as the managing editor of 'High Times' until 2001.
  Fact 0.4: Zena Tsarfin served as the managing editor of 'High Times' again from March 2006 to January 2007.
  Fact 0.5: From 2014 to 2016, Zena Tsarfin was director of digital media at 'High Times'.
Sentence 1: Brooklyn College is a public college in Brooklyn, New York City. It is part of the City University of New York.
  Fact 1.0: Brooklyn College is a public college in Brooklyn, New York City.
  Fact 1.1: Brooklyn College is part of the City University of New York.

Retrieved items:
<item 1>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 1>

<item 2>
Olivera Katarina
As a child, Olivera Katarina attended piano and ballet lessons. In 1959, she went to Paris and enrolled the Alliance Française school in order to improve her
French language skills. Olivera Katarina initially enrolled the University of Belgrade Faculty of Law before switching to the Faculty of Dramatic Arts. Among
her mates at the Faculty of Dramatic Arts were Milena Dravić and Petar Kralj.
</item 2>

<item 3>
Roza Eskenazi
Eskenazi was born Sarah Skinazi to an impoverished Sephardic Jewish family in Istanbul, in the Constantinople Vilayet of the Ottoman Empire. Throughout her
career she hid her real date of birth, and claimed to have been born in 1910. In fact, she was at least a decade older, and was likely born sometime between
1895 and 1897. Her father, Avram Skinazi, was a rag dealer. In addition to Roza, he and his wife Flora had two sons, Nisim, the eldest, and Sami.
</item 3>

<item 4>
Zena Tsarfin
Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College. While attending college, she entered the publishing industry
at 19 as an intern for the magazine "High Times". She later returned to "High Times", serving as the magazine's managing editor until 2001 and then again from
March 2006 to January 2007. From 2014–2016, Tsarfin was"High Times"' director of digital media.
</item 4>

<item 5>
Natalie Turner
Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in
Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
</item 5>

<item 6>
Martha Graham Center of Contemporary Dance
Martha Graham Center of Contemporary Dance is located in New York City and is the headquarters to the Martha Graham School of Contemporary Dance and the Martha
Graham Dance Company, which is the oldest continually performing dance company in the world. The School is focused on teaching Graham's technique; some of its
faculty were trained by Graham herself.
</item 6>

<item 7>
Kamshad Kooshan
Since graduating from San Francisco State University and studying at American Conservatory of Theater, Kamshad Kooshan has written and directed three short
films, with the last one, The Last Illusion touring such venues as American Film Institute and UCLA Film & Television Archive. He has taught at the Graduate
Motion Picture & Video department of Academy of Art University in San Francisco for four years.
</item 7>

<item 8>
Zec Trinité
The ZEC Trinity is a "zone d'exploitation contrôlée" (controlled harvesting zone) (ZEC) in the municipality of the town of Baie-Trinité, in the Manicouagan
Regional County Municipality (RCM), in the administrative region of Côte-Nord (North Shore), in Quebec, in Canada.
</item 8>

<item 9>
Safari School
Safari School is a BBC Two reality television series presented by Dr Charlotte Uhlenbroek in which eight celebrities take part in a four-week ranger training
course in the Shamwari Game Reserve in South Africa.
</item 9>

<item 10>
Jill Bauman
Jill Bauman got her Bachelor of Arts from Adelphi University. She did her Graduate work at Adelphi University and Queens College. She is a Life Member of the
Art Students League of New York.
</item 10>

<item 11>
Dimitar Zograf
Born in Samokov to the family of Hristo Dimitrov, the founder of the Samokov iconographic school, Dimitar was the elder brother of the better-known painter
Zahari Zograf. Dimitar was taught iconography by his father in his workshop and by his father's death in 1819 he was already an accomplished painter, taking the
leadership of his father's workshop and often working for the same monasteries and architects as his father.
</item 11>

<item 12>
Alexander Military Law Academy
Alexander Military Law Academy () (1867–1917) was an educational institution in Russian Empire that provided military law education for officers of Russian Army
and Fleet. It was established in 1867 and named after his founder, Emperor Alexander II of Russia in 1908. The Academy was situated in St. Petersburg by 96
Moika Embankment, along with many other institutions of military education.
</item 12>

<item 13>
Karen Sillas
The daughter of a Greek father and a Swedish mother, Sillas was born in Brooklyn and graduated from the Acting Conservatory of the State University of New York
at Purchase (SUNY Purchase).
</item 13>

<item 14>
Roshni Nadar
Roshni Nadar grew up in Delhi, studied in Vasant Valley School and graduated from Northwestern University majoring in Communication with a focus on
Radio/TV/Film. She also graduated with a Masters in Business Administration having a focus on Social Enterprise Management and Strategy from the Kellogg School
of Management. She worked in various companies as a producer before joining HCL. Within a year of her joining HCL, she was elevated as executive director and
CEO of HCL Corporation.
</item 14>

<item 15>
Summer School Teachers
Summer School Teachers is a 1974 feature film directed and written by Barbara Peeters and starring Candice Rialson. It is about three female friends who all
teach at a school over the summer.
</item 15>

<item 16>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 16>

<item 17>
Eugene Paul Nassar
Nassar was founder and former Director of the Ethnic Heritage Studies Center at Utica College. His Papers, which include many items—such as notices and reviews
of his work— are housed in the Archives of Utica College.
</item 17>

<item 18>
Werner Erhard and Associates
Werner Erhard and Associates, also known as WE&A or as WEA, operated as a commercial entity from February 1981 until early 1991. It replaced Erhard Seminars
Training, Inc. as the vehicle for delivering the "est" training, and offered what some people refer to as personal and professional development programs.
Initially WE&A marketed and staged the "est" training (in the form of the "est" seminars and workshops), but in 1984 the est Training was replaced by a more
modern, briefer, rigorous and philosophical program based on Werner Erhard's teachings called "The Forum".
</item 18>

<item 19>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 19>

<item 20>
Maria Goranova
Maria Goranova (Bulgarian: Мария Горанова) is an associate professor of management at the University of Wisconsin Milwaukee. She conducts research on
shareholder empowerment and activism, corporate governance, and corporate strategy. She serves on the editorial board of Journal of Management, and is a member
of the Academy of Management, International Association for Business and Society, and Strategic Management Society. Her research has been published in a number
of leading journals including Strategic Management Journal, Organization Science, Academy of Management Perspectives, Journal of Business Research, and Academy
of Management Proceedings. She is also recipient of Distinguished Paper and Best Reviewer Awards from the Academy of Management.
</item 20>
=== END ITEM id=9451c1bb61ef8c82 ===

=== ITEM id=5955d2f3e4f8fb1d ===
Gold sentences and facts:
Sentence 0: The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the largest completely within the state.
  Fact 0.0: The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland.
  Fact 0.1: There are three main river drainages for central Maryland.
  Fact 0.2: The Potomac River lies to the west of central Maryland and passes through Washington, D.C.
  Fact 0.3: The Patapsco River lies to the northeast of central Maryland and passes through Baltimore.
  Fact 0.4: The Patuxent River lies between the Potomac River and the Patapsco River.
  Fact 0.5: The Patuxent watershed had a rapidly growing population of 590,769 in 2000.
  Fact 0.6: The Patuxent River is the largest river entirely within Maryland.
  Fact 0.7: The Patuxent River is the longest river entirely within Maryland.
  Fact 0.8: The Patuxent watershed is the largest watershed completely within Maryland.
Sentence 1: A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years (average 9.85). A US breed club survey puts the average lifespan at 9.4 years. 1 in 4 lived to 13 years or more while 1 in 5 do n't live past 5 years.
  Fact 1.0: A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years.
  Fact 1.1: A UK Kennel Club survey puts the average lifespan of the breed at 9.85 years.
  Fact 1.2: A US breed club survey puts the average lifespan of the breed at 9.4 years.
  Fact 1.3: 1 in 4 of the breed lived to 13 years or more.
  Fact 1.4: 1 in 5 of the breed do not live past 5 years.

Retrieved items:
<item 1>
Iberian frog
The Iberian frog,Iberian stream frog or rana patilarga ("Rana iberica") is a species of frog in the family Ranidae found in Portugal and Spain. Its natural
habitats are rivers, mountain streams and swamps. It is threatened by habitat loss, introduced species, climate change, water contamination, and increased
ultraviolet radiation.
</item 1>

<item 2>
Golden Retriever
The Golden Retriever was originally bred in Scotland in the mid-19th century. At that time, wildfowl hunting was a popular sport for the wealthy Scottish elite,
but the existing retriever breeds were inadequate for retrieving downed game from both water and land. Retrieving from both land and water was necessary because
the hunting grounds of the time were pocketed with marshy ponds and rivers. Consequently, the best water spaniels were crossed with the existing retrievers,
resulting in the establishment of the breed today known as the Golden Retriever. The Golden Retriever was first developed near Glen Affric in Scotland, at
``Guisachan '', the highland estate of Dudley Marjoribanks, 1st Baron Tweedmouth. For many years, what breeds were originally crossed was disputed, but in 1952,
the publication of Marjoribanks' breeding records from 1835 to 1890 dispelled the myth concerning the purchase of a whole troupe of Russian tracker sheepdogs
from a visiting circus; instead it details a careful line - breeding program. Commonly, the breed is said to have originated from the Russian tracker.
</item 2>

<item 3>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 3>

<item 4>
Paterson River
Paterson River, a perennial river that is part of the Hunter River catchment, is located in the Hunter and Mid North Coast regions of New South Wales,
Australia.
</item 4>

<item 5>
A Dog's Purpose (film)
His strong spirit is reborn and reincarnated as a newborn Retriever puppy in 1961. Toby leaves his cage at a puppy mill and is found by two garbage men who plan
to sell him for their own profit. They leave to drink and Toby is spotted locked inside their pick - up truck by a young boy named Ethan and his mother, who
rescue him from the brink of death by heatstroke. After they convince Ethan's father, the dog is allowed to stay and renamed Bailey.
</item 5>

<item 6>
Chesapeake Bay Retriever
A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years (average 9.85). A US breed club survey puts the average lifespan at 9.4 years. 1 in
4 lived to 13 years or more while 1 in 5 do n't live past 5 years.
</item 6>

<item 7>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 7>

<item 8>
Dark Run
Dark Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through Union Township.
The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class D Wild Trout Waters. Eight species of
fish inhabit the stream. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the main soil is the Leck Kill soil. The stream
has several unnamed tributaries.
</item 8>

<item 9>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 9>

<item 10>
Angwantibo
The males mate with all available females whose territory overlaps with theirs. Copulation takes place hanging onto a branch. Gestation lasts 130 days and
births are of a single offspring. The juvenile clasps itself first to the belly of the mother and later she may park her offspring on a branch while she goes
searching for food. Within three to four months the young are weaned, at about six months it leaves its mother, and at an age of eight to ten months it becomes
fully mature. The life expectancy of angwantibos is at most 13 years.
</item 10>

<item 11>
Beaurivage River
The Beaurivage River is a river in Quebec that flows from Thetford Mines and empties in the Chaudière River, near Saint-Romuald, Quebec. It is a body of water
mostly known for its annual canoe race beginning at Saint-Patrice-de-Beaurivage, Quebec and finishing at Saint-Gilles, Quebec.
</item 11>

<item 12>
Philadelphia
Historically, Philadelphia sourced its water by the Fairmount Water Works, the nation's first major urban water supply system. In 1909, Water Works was
decommissioned as the city transitioned to modern sand filtration methods. Today, the Philadelphia Water Department (PWD) provides drinking water, wastewater
collection, and stormwater services for Philadelphia, as well as surrounding counties. PWD draws about 57 percent of its drinking water from the Delaware River
and the balance from the Schuylkill River. The public wastewater system consists of three water pollution control plants, 21 pumping stations, and about 3,657
miles of sewers. A 2007 investigation by the Environmental Protection Agency found elevated levels of Iodine-131 in the city's potable water.[citation needed]
In 2012, the EPA's readings discovered that the city had the highest readings of I-131 in the nation. The city campaigned against an Associated Press report
that the high levels of I-131 were the results of local gas drilling in the Upper Delaware River.[citation needed]
</item 12>

<item 13>
Rudy Boesch
Boesch was born and raised in Rochester, New York, and enlisted in the United States Navy at age 17. He became a Underwater Demolition Team (UDT) Frogman in
1951, serving on two UDT Teams. He was chosen as one of the first SEALs, becoming Chief of the Boat of newly created SEAL Team TWO in 1962. Starting in 1968 and
1970, Boesch completed two combat deployments during the Vietnam War, where he earned the Bronze Star for heroic action. During that time and later, Boesch set
physical and operational standards at SEAL Team TWO. In 1987, he became Senior Enlisted Advisor for United States Special Operations Command. Designated the
"Bullfrog", the longest-serving SEAL still on active duty, Boesch achieved considerable renown within the force for his physical fitness training regimens and
his military appearance. After 45 years of continuous service, he retired from the Navy in 1990 as a Master Chief Petty Officer.
</item 13>

<item 14>
Montana
Montana contains thousands of named rivers and creeks, 450 miles (720 km) of which are known for "blue-ribbon" trout fishing. Montana's water resources provide
for recreation, hydropower, crop and forage irrigation, mining, and water for human consumption. Montana is one of few geographic areas in the world whose
rivers form parts of three major watersheds (i.e. where two continental divides intersect). Its rivers feed the Pacific Ocean, the Gulf of Mexico, and Hudson
Bay. The watersheds divide at Triple Divide Peak in Glacier National Park.
</item 14>

<item 15>
USS Reliable (SP-352)
USS "Reliable" (SP-352) was a boat or ship which the United States Navy at least considered for service during World War I. Although she received the section
patrol number 352, no record of her characteristics or service have been found.
</item 15>

<item 16>
Partridge Lake (BC-Yukon)
Partridge Lake is a lake in the Yukon and British Columbia, Canada that is part of the Bering Sea drainage basin. The primary inflow, at the south, and outflow,
at the north, is the Partridge River, which flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea. A
secondary inflow, at the southwest, is Jones Creek.
</item 16>

<item 17>
USS Pegasus (PHM-1)
USS "Pegasus" (PHM-1) was the lead ship of her class of hydrofoils operated by the United States Navy. "Pegasus" class vessels were designed for high speed and
mobility, and carried a powerful armament for their size.
</item 17>

<item 18>
Clearwater River (Quebec)
The Clearwater River (in French: Rivière à l'Eau Claire) is a river flowing on the east shore of Lake Guillaume-Delisle (formerly designated "Richmond Gulf"),
which empties into the Hudson Bay. The "Clearwater River" is located in Nunavik, in the west of the Labrador peninsula, in the administrative region of
Nord-du-Québec, in Quebec, in Canada. This river drains Clearwater Lake into Lac Guillaume-Delisle.
</item 18>

<item 19>
Portugal
There are more than 100 freshwater fish species, varying from the giant European catfish (in the Tagus International Natural Park) to some small and endemic
species that live only in small lakes (along the western portion of country, for example). Some of these rare and specific species are highly endangered because
of habitat loss, pollution and drought. Up-welling along the west coast of Portugal makes the sea extremely rich in nutrients and diverse species of marine
fish; the Portuguese marine waters are one of the richest in the world. Marine fish species are more common, and include thousands of species, such as the
sardine (Sardina pilchardus), tuna and Atlantic mackerel. Bioluminescent species are also well represented (including species in different colour spectrum and
forms), like the glowing plankton that are possible to observe in some beaches.
</item 19>

<item 20>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 20>
=== END ITEM id=5955d2f3e4f8fb1d ===

=== ITEM id=15cc708452eb3eb9 ===
Gold sentences and facts:
Sentence 0: USB was designed to standardize the connection of computer peripherals (including keyboards, pointing devices, digital cameras, printers, portable media players, disk drives and network adapters) to personal computers, both to communicate and to supply electric power. It has become commonplace on other devices, such as smartphones, PDAs and video game consoles. USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports, as well as separate power chargers for portable devices.
  Fact 0.0: USB was designed to standardize the connection of computer peripherals to personal computers.
  Fact 0.1: USB was designed to standardize the connection of computer peripherals, including keyboards, pointing devices, digital cameras, printers, portable media players, disk drives and network adapters, to personal computers.
  Fact 0.2: USB was designed to both communicate with and supply electric power to computer peripherals.
  Fact 0.3: USB has become commonplace on other devices, such as smartphones, PDAs and video game consoles.
  Fact 0.4: USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports.
  Fact 0.5: USB has effectively replaced separate power chargers for portable devices.
Sentence 1: A unit load is defined as 100 mA in USB 1.x and 2.0, and 150 mA in USB 3.0. A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500 mA), or six unit loads in USB 3.0 (900 mA). There are two types of devices: low-power and high-power. A low-power device (such as a USB HID) draws at most one-unit load, with minimum operating voltage of 4.4 V in USB 2.0, and 4 V in USB 3.0. A high-power device draws, at most, the maximum number of unit loads the standard permits. Every device functions initially as low-power (including high-power functions during their low-power enumeration phases), but may request high-power, and get it if available on the providing bus.
  Fact 1.0: A unit load is defined as 100 mA in USB 1.x and 2.0.
  Fact 1.1: A unit load is defined as 150 mA in USB 3.0.
  Fact 1.2: A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500 mA).
  Fact 1.3: A device may draw a maximum of six unit loads from a port in USB 3.0 (900 mA).
  Fact 1.4: There are two types of devices: low-power and high-power.
  Fact 1.5: A low-power device (such as a USB HID) draws at most one unit load.
  Fact 1.6: A low-power device has a minimum operating voltage of 4.4 V in USB 2.0.
  Fact 1.7: A low-power device has a minimum operating voltage of 4 V in USB 3.0.
  Fact 1.8: A high-power device draws at most the maximum number of unit loads the standard permits.
  Fact 1.9: Every device functions initially as low-power, including high-power functions during their low-power enumeration phases.
  Fact 1.10: A device may request high-power and get it if available on the providing bus.

Retrieved items:
<item 1>
Hypertext Transfer Protocol
Development of HTTP was initiated by Tim Berners-Lee at CERN in 1989. Development of HTTP standards was coordinated by the Internet Engineering Task Force
(IETF) and the World Wide Web Consortium (W3C), culminating in the publication of a series of Requests for Comments (RFCs). The first definition of HTTP/1.1,
the version of HTTP still in common use, occurred in RFC 2068 in 1997, although this was made obsolete by RFC 2616 in 1999 and then again by the RFC 7230 family
of RFCs in 2014.
</item 1>

<item 2>
.250-3000 Savage
The .250-3000 Savage is a rifle cartridge created by Charles Newton in 1915 and is also known as the .250 Savage. It was designed to be used in the Savage Model
99 hammerless lever action rifle. The name comes from its original manufacturer, Savage Arms, and the fact that the original load achieved a 3,000 ft/s
(910 m/s) velocity with an 87 grain (5.6 g) bullet.
</item 2>

<item 3>
USB
Firstly conceived and still used today for optical storage devices (CD-RW drives, DVD drives, etc.), several manufacturers offer external portable USB hard disk
drives, or empty enclosures for disk drives. These offer performance comparable to internal drives, limited by the current number and types of attached USB
devices, and by the upper limit of the USB interface (in practice about 30 MB/s for USB 2.0 and potentially 400 MB/s or more for USB 3.0). These external drives
typically include a "translating device" that bridges between a drive's interface to a USB interface port. Functionally, the drive appears to the user much like
an internal drive. Other competing standards for external drive connectivity include eSATA, ExpressCard, FireWire (IEEE 1394), and most recently Thunderbolt.
</item 3>

<item 4>
USB
USB was designed to standardize the connection of computer peripherals (including keyboards, pointing devices, digital cameras, printers, portable media
players, disk drives and network adapters) to personal computers, both to communicate and to supply electric power. It has become commonplace on other devices,
such as smartphones, PDAs and video game consoles. USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports, as well as
separate power chargers for portable devices.
</item 4>

<item 5>
.700 Nitro Express
The .700 Nitro Express (17.8×89mmR) is a big game rifle cartridge made by Holland & Holland, London, England. It was developed in 1988 by Jim Bell and William
Feldstein and built by H&H. Feldstein had tried unsuccessfully to get H&H to build a .600 Nitro Express for him, but they had already ceased production.
However, when Bell and Feldstein produced the entirely new .700 Nitro Express cartridge, they were able to attract the interest of H&H, which was looking for a
new big-bore cartridge. After production began, the backlog of orders was so great that it continued to 2007 and H&H restarted the production of .600 Nitro
Express guns.
</item 5>

<item 6>
Dell
Dell was the first company to publicly state a timeline for the elimination of toxic polyvinyl chloride (PVC) and brominated flame retardants (BFRs), which it
planned to phase out by the end of 2009. It revised this commitment and now aims to remove these toxics by the end of 2011 but only in its computing products.
In March 2010, Greenpeace activists protested at Dell offices in Bangalore, Amsterdam and Copenhagen calling for Dell’s founder and CEO Michael Dell to ‘drop
the toxics’ and claiming that Dell’s aspiration to be ‘the greenest technology company on the planet’ was ‘hypocritical’. Dell has launched its first products
completely free of PVC and BFRs with the G-Series monitors (G2210 and G2410) in 2009.
</item 6>

<item 7>
IPod
Apple introduced a new 8-pin dock connector, named Lightning, on September 12, 2012 with their announcement of the iPhone 5, the fifth generation iPod Touch,
and the seventh generation iPod Nano, which all feature it. The new connector replaces the older 30-pin dock connector used by older iPods, iPhones, and iPads.
Apple Lightning cables have pins on both sides of the plug so it can be inserted with either side facing up.
</item 7>

<item 8>
USB
The original USB 1.0 specification, which was introduced in January 1996, defined data transfer rates of 1.5 Mbit/s "Low Speed" and 12 Mbit/s "Full Speed".
Microsoft Windows 95, OSR 2.1 provided OEM support for the devices. The first widely used version of USB was 1.1, which was released in September 1998. The 12
Mbit/s data rate was intended for higher-speed devices such as disk drives, and the lower 1.5 Mbit/s rate for low data rate devices such as joysticks. Apple
Inc.'s iMac was the first mainstream product with USB and the iMac's success popularized USB itself. Following Apple's design decision to remove all legacy
ports from the iMac, many PC manufacturers began building legacy-free PCs, which led to the broader PC market using USB as a standard.
</item 8>

<item 9>
Dell
Subsidies from the Polish government did keep Dell for a long time. After ending assembly in the Limerick plant the Cherrywood Technology Campus in Dublin was
the largest Dell office in the republic with over 1200 people in sales (mainly UK & Ireland), support (enterprise support for EMEA) and research and development
for cloud computing, but no more manufacturing except Dell's Alienware subsidiary, which manufactures PCs in an Athlone, Ireland plant. Whether this facility
will remain in Ireland is not certain. Construction of EMF4 in Łódź, Poland has started[update]: Dell started production there in autumn 2007.
</item 9>

<item 10>
USB
USB 2.0 provides for a maximum cable length of 5 meters for devices running at Hi Speed (480 Mbit/s). The primary reason for this limit is the maximum allowed
round-trip delay of about 1.5 μs. If USB host commands are unanswered by the USB device within the allowed time, the host considers the command lost. When
adding USB device response time, delays from the maximum number of hubs added to the delays from connecting cables, the maximum acceptable delay per cable
amounts to 26 ns. The USB 2.0 specification requires that cable delay be less than 5.2 ns per meter (192 000 km/s, which is close to the maximum achievable
transmission speed for standard copper wire).
</item 10>

<item 11>
System X (computing)
System X (pronounced ""System Ten"") was a supercomputer assembled by Virginia Tech's Advanced Research Computing facility in the summer of 2003. Costing US$5.2
million, it was originally composed of 1,100 Apple Power Mac G5 computers with dual 2.0 GHz processors. System X was decommissioned on May 21, 2012.
</item 11>

<item 12>
USB flash drive
USB flash drives use the USB mass storage device class standard, supported natively by modern operating systems such as Windows, Linux, macOS and other Unix -
like systems, as well as many BIOS boot ROMs. USB drives with USB 2.0 support can store more data and transfer faster than much larger optical disc drives like
CD - RW or DVD - RW drives and can be read by many other systems such as the Xbox 360, PlayStation 3, DVD players, automobile entertainment systems, and in a
number of handheld devices such as smartphones and tablet computers, though the electronically similar SD card is better suited for those devices.
</item 12>

<item 13>
USB
USB mice and keyboards can usually be used with older computers that have PS/2 connectors with the aid of a small USB-to-PS/2 adapter. For mice and keyboards
with dual-protocol support, an adaptor that contains no logic circuitry may be used: the hardware in the USB keyboard or mouse is designed to detect whether it
is connected to a USB or PS/2 port, and communicate using the appropriate protocol. Converters also exist that connect PS/2 keyboards and mice (usually one of
each) to a USB port. These devices present two HID endpoints to the system and use a microcontroller to perform bidirectional data translation between the two
standards.
</item 13>

<item 14>
USB
These and other differences reflect the differing design goals of the two buses: USB was designed for simplicity and low cost, while FireWire was designed for
high performance, particularly in time-sensitive applications such as audio and video. Although similar in theoretical maximum transfer rate, FireWire 400 is
faster than USB 2.0 Hi-Bandwidth in real-use, especially in high-bandwidth use such as external hard-drives. The newer FireWire 800 standard is twice as fast as
FireWire 400 and faster than USB 2.0 Hi-Bandwidth both theoretically and practically. However, Firewire's speed advantages rely on low-level techniques such as
direct memory access (DMA), which in turn have created opportunities for security exploits such as the DMA attack.
</item 14>

<item 15>
Windows Server 2012
Specification Windows Server 2012 Windows Server 2008 R2 Physical processors 64 64 Logical processors when Hyper - V is disabled 640 256 Logical processors when
Hyper - V is enabled 320 64 Memory 4 TB 2 TB Failover cluster nodes (in any single cluster) 64 16
</item 15>

<item 16>
MS-DOS
MS - DOS (/ ˌɛmˌɛsˈdɒs / em - ess - DOSS; acronym for Microsoft Disk Operating System) is an operating system for x86 - based personal computers mostly
developed by Microsoft. Collectively, MS - DOS, its rebranding as IBM PC DOS, and some operating systems attempting to be compatible with MS - DOS, are
sometimes referred to as ``DOS ''(which is also the generic acronym for disk operating system). MS - DOS was the main operating system for IBM PC compatible
personal computers during the 1980s and the early 1990s, when it was gradually superseded by operating systems offering a graphical user interface (GUI), in
various generations of the graphical Microsoft Windows operating system.
</item 16>

<item 17>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 17>

<item 18>
IPod
From the fifth-generation iPod on, Apple introduced a user-configurable volume limit in response to concerns about hearing loss. Users report that in the
sixth-generation iPod, the maximum volume output level is limited to 100 dB in EU markets. Apple previously had to remove iPods from shelves in France for
exceeding this legal limit. However, users that have bought a new sixth-generation iPod in late 2013 have reported a new option that allowed them to disable the
EU volume limit. It has been said that these new iPods came with an updated software that allowed this change. Older sixth-generation iPods, however, are unable
to update to this software version.
</item 18>

<item 19>
USB
In general, USB cables have only plugs on their ends, while hosts and devices have only receptacles. Hosts almost universally have Type-A receptacles, while
devices have one or another Type-B variety. Type-A plugs mate only with Type-A receptacles, and the same applies to their Type-B counterparts; they are
deliberately physically incompatible. However, an extension to the USB standard specification called USB On-The-Go (OTG) allows a single port to act as either a
host or a device, which is selectable by the end of the cable that plugs into the receptacle on the OTG-enabled unit. Even after the cable is hooked up and the
units are communicating, the two units may "swap" ends under program control. This capability is meant for units such as PDAs in which the USB link might
connect to a PC's host port as a device in one instance, yet connect as a host itself to a keyboard and mouse device in another instance.
</item 19>

<item 20>
USB
On Dell and Toshiba laptops, the port is marked with the standard USB symbol with an added lightning bolt icon on the right side. Dell calls this feature
PowerShare, while Toshiba calls it USB Sleep-and-Charge. On Acer Inc. and Packard Bell laptops, sleep-and-charge USB ports are marked with a non-standard symbol
(the letters USB over a drawing of a battery); the feature is simply called Power-off USB. On some laptops such as Dell and Apple MacBook models, it is possible
to plug a device in, close the laptop (putting it into sleep mode) and have the device continue to charge.[citation needed]
</item 20>

<item 21>
USB
Various connectors have been used for smaller devices such as digital cameras, smartphones, and tablet computers. These include the now-deprecated (i.e.
de-certified but standardized) mini-A and mini-AB connectors; mini-B connectors are still supported, but are not OTG-compliant (On The Go, used in mobile
devices). The mini-B USB connector was standard for transferring data to and from the early smartphones and PDAs. Both mini-A and mini-B plugs are approximately
3 by 7 mm; the mini-A connector and the mini-AB receptacle connector were deprecated on 23 May 2007.
</item 21>

<item 22>
USB
The micro plug design is rated for at least 10,000 connect-disconnect cycles, which is more than the mini plug design. The micro connector is also designed to
reduce the mechanical wear on the device; instead the easier-to-replace cable is designed to bear the mechanical wear of connection and disconnection. The
Universal Serial Bus Micro-USB Cables and Connectors Specification details the mechanical characteristics of micro-A plugs, micro-AB receptacles (which accept
both micro-A and micro-B plugs), and micro-B plugs and receptacles, along with a standard-A receptacle to micro-A plug adapter.
</item 22>

<item 23>
USB
Some non-standard USB devices use the 5 V power supply without participating in a proper USB network, which negotiates power draw with the host interface. These
are usually called USB decorations.[citation needed] Examples include USB-powered keyboard lights, fans, mug coolers and heaters, battery chargers, miniature
vacuum cleaners, and even miniature lava lamps. In most cases, these items contain no digital circuitry, and thus are not standard compliant USB devices. This
may cause problems with some computers, such as drawing too much current and damaging circuitry. Prior to the Battery Charging Specification, the USB
specification required that devices connect in a low-power mode (100 mA maximum) and communicate their current requirements to the host, which then permits the
device to switch into high-power mode.
</item 23>

<item 24>
Visual acuity
A reference value above which visual acuity is considered normal is called 6 / 6 vision, the USC equivalent of which is 20 / 20 vision: At 6 meters or 20 feet,
a human eye with that performance is able to separate contours that are approximately 1.75 mm apart. Vision of 6 / 12 corresponds to lower, vision of 6 / 3 to
better performance. Normal individuals have an acuity of 6 / 4 or better (depending on age and other factors).
</item 24>

<item 25>
USB
USB device communication is based on pipes (logical channels). A pipe is a connection from the host controller to a logical entity, found on a device, and named
an endpoint. Because pipes correspond 1-to-1 to endpoints, the terms are sometimes used interchangeably. A USB device could have up to 32 endpoints (16 IN, 16
OUT), though it's rare to have so many. An endpoint is defined and numbered by the device during initialization (the period after physical connection called
"enumeration") and so is relatively permanent, whereas a pipe may be opened and closed.
</item 25>

<item 26>
USB
Though most computers since mid-2004 can boot from USB mass storage devices, USB is not intended as a primary bus for a computer's internal storage. Buses such
as Parallel ATA (PATA or IDE), Serial ATA (SATA), or SCSI fulfill that role in PC class computers. However, USB has one important advantage, in that it is
possible to install and remove devices without rebooting the computer (hot-swapping), making it useful for mobile peripherals, including drives of various kinds
(given SATA or SCSI devices may or may not support hot-swapping).
</item 26>

<item 27>
Internet service provider
For customers with more demanding requirements (such as medium-to-large businesses, or other ISPs) can use higher-speed DSL (such as single-pair high-speed
digital subscriber line), Ethernet, metropolitan Ethernet, gigabit Ethernet, Frame Relay, ISDN Primary Rate Interface, ATM (Asynchronous Transfer Mode) and
synchronous optical networking (SONET).
</item 27>

<item 28>
VT100
The VT100 is a video terminal, introduced in August 1978 by Digital Equipment Corporation (DEC). It was one of the first terminals to support ANSI escape codes
for cursor control and other tasks, and added a number of extended codes for special features like controlling the status lights on the keyboard. This led to
rapid uptake of the ANSI standard, becoming the de facto standard for terminal emulators.
</item 28>

<item 29>
Database
As computers grew in speed and capability, a number of general-purpose database systems emerged; by the mid-1960s a number of such systems had come into
commercial use. Interest in a standard began to grow, and Charles Bachman, author of one such product, the Integrated Data Store (IDS), founded the "Database
Task Group" within CODASYL, the group responsible for the creation and standardization of COBOL. In 1971 the Database Task Group delivered their standard, which
generally became known as the "CODASYL approach", and soon a number of commercial products based on this approach entered the market.
</item 29>

<item 30>
Nintendo Entertainment System
Nintendo was not as restrictive as Sega, which did not permit third-party publishing until Mediagenic in late summer 1988. Nintendo's intention, however, was to
reserve a large part of NES game revenue for itself. Nintendo required that they be the sole manufacturer of all cartridges, and that the publisher had to pay
in full before the cartridges for that game be produced. Cartridges could not be returned to Nintendo, so publishers assumed all the risk. As a result, some
publishers lost more money due to distress sales of remaining inventory at the end of the NES era than they ever earned in profits from sales of the games.
Because Nintendo controlled the production of all cartridges, it was able to enforce strict rules on its third-party developers, which were required to sign a
contract by Nintendo that would obligate these parties to develop exclusively for the system, order at least 10,000 cartridges, and only make five games per
year. A 1988 shortage of DRAM and ROM chips also reportedly caused Nintendo to only permit 25% of publishers' requests for cartridges. This was an average
figure, with some publishers receiving much higher amounts and others almost none.
</item 30>

<item 31>
USB
A unit load is defined as 100 mA in USB 1.x and 2.0, and 150 mA in USB 3.0. A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500
mA), or six unit loads in USB 3.0 (900 mA). There are two types of devices: low-power and high-power. A low-power device (such as a USB HID) draws at most
one-unit load, with minimum operating voltage of 4.4 V in USB 2.0, and 4 V in USB 3.0. A high-power device draws, at most, the maximum number of unit loads the
standard permits. Every device functions initially as low-power (including high-power functions during their low-power enumeration phases), but may request
high-power, and get it if available on the providing bus.
</item 31>

<item 32>
14.5×114mm
The 14.5×114mm (.57 Cal) is a heavy machine gun and anti-materiel rifle cartridge used by the Soviet Union, the former Warsaw Pact, modern Russia, and other
countries.
</item 32>

<item 33>
NEMA connector
NEMA connectors are power plugs and receptacles used for AC mains electricity in North America and other countries that use the standards set by the US National
Electrical Manufacturers Association. NEMA wiring devices are made in current ratings from 15 to 60 amperes (A), with voltage ratings from 125 to 600 volts (V).
Different combinations of contact blade widths, shapes, orientation, and dimensions create non-interchangeable connectors that are unique for each combination
of voltage, electric current carrying capacity, and grounding system.
</item 33>

<item 34>
Force
In this equation, a dimensional constant  is used to describe the relative strength of gravity. This constant has come to be known as Newton's Universal
Gravitation Constant, though its value was unknown in Newton's lifetime. Not until 1798 was Henry Cavendish able to make the first measurement of  using a
torsion balance; this was widely reported in the press as a measurement of the mass of the Earth since knowing  could allow one to solve for the Earth's mass
given the above equation. Newton, however, realized that since all celestial bodies followed the same laws of motion, his law of gravity had to be universal.
Succinctly stated, Newton's Law of Gravitation states that the force on a spherical object of mass  due to the gravitational pull of mass  is
</item 34>

<item 35>
IPod
The third-generation iPod had a weak bass response, as shown in audio tests. The combination of the undersized DC-blocking capacitors and the typical
low-impedance of most consumer headphones form a high-pass filter, which attenuates the low-frequency bass output. Similar capacitors were used in the
fourth-generation iPods. The problem is reduced when using high-impedance headphones and is completely masked when driving high-impedance (line level) loads,
such as an external headphone amplifier. The first-generation iPod Shuffle uses a dual-transistor output stage, rather than a single capacitor-coupled output,
and does not exhibit reduced bass response for any load.
</item 35>

<item 36>
USB
The design architecture of USB is asymmetrical in its topology, consisting of a host, a multitude of downstream USB ports, and multiple peripheral devices
connected in a tiered-star topology. Additional USB hubs may be included in the tiers, allowing branching into a tree structure with up to five tier levels. A
USB host may implement multiple host controllers and each host controller may provide one or more USB ports. Up to 127 devices, including hub devices if
present, may be connected to a single host controller. USB devices are linked in series through hubs. One hub—built into the host controller—is the root hub.
</item 36>

<item 37>
USB
When a USB device is first connected to a USB host, the USB device enumeration process is started. The enumeration starts by sending a reset signal to the USB
device. The data rate of the USB device is determined during the reset signaling. After reset, the USB device's information is read by the host and the device
is assigned a unique 7-bit address. If the device is supported by the host, the device drivers needed for communicating with the device are loaded and the
device is set to a configured state. If the USB host is restarted, the enumeration process is repeated for all connected devices.
</item 37>

<item 38>
Data Protection Directive
The Data Protection Directive (officially Directive 95/46/EC on the protection of individuals with regard to the processing of personal data (PII (US)) and on
the free movement of such data) was a European Union directive adopted in 1995 which regulates the processing of personal data within the European Union. It is
an important component of EU privacy and human rights law.
</item 38>

<item 39>
120-pounder Whitworth naval gun
The 120-pounder Whitworth naval gun was designed by Joseph Whitworth during the 1860s. It was a rifled muzzle loader and used his hexagonal rifled bore design,
the principle of which is described in the article on the 70-pounder Whitworth naval gun.
</item 39>

<item 40>
.50 BMG
During World War II the .50 BMG was primarily used in the M2 Browning machine gun, in both its "light barrel" aircraft mount version and the "heavy barrel" (HB)
version on ground vehicles, for anti-aircraft purposes. An upgraded variant of the M2 Browning HB machine gun used during World War II is still in use today.
Since the mid-1950s, some armored personnel carriers and utility vehicles have been made to withstand 12.7 mm machine gun fire, restricting the destructive
capability of the M2. It still has more penetrating power than lighter weapons such as general-purpose machine guns, though it is significantly heavier and more
cumbersome to transport. Its range and accuracy, however, are superior to light machine guns when fixed on tripods, and it has not been replaced as the standard
caliber for Western vehicle-mounted machine guns (Soviet and CIS armored vehicles mount 12.7×108mm NSVs, which are ballistically similar to .50 BMGs).
</item 40>

<item 41>
Heavy machine gun
The modern definition refers to a class of large-caliber (generally .50 or 12.7mm) machine guns, pioneered by John Moses Browning with the M2 machine gun.
These weapons are designed to provide increased range, penetration and destructive power against vehicles, buildings, aircraft and light fortifications beyond
the standard rifle calibers used in medium or general-purpose machine gun, or the intermediate cartridges used in light machine guns. In this sense, the "heavy"
aspect of the weapon refers to its superior power and range over light- and medium-caliber weapons, in addition to its weight. This class of machine gun came
into widespread use during World War II, when the M2 was used widely in fortifications, on vehicles and in aircraft by American forces. A similar HMG capacity
was later fielded by the Soviets in the form of Vasily Degtyaryov's DShK in 12.7×108mm. The ubiquitous German MG42 general-purpose machine gun, though
well-suited against infantry, lacked the M2's anti-fortification and anti-vehicle capability, a fact that was noted and lamented by the Germans.
</item 41>

<item 42>
Neville A. Stanton
Neville A. Stanton is a British Professor of Human Factors and Ergonomics at the University of Southampton. Prof Stanton is a Chartered Engineer (C.Eng),
Chartered Psychologist (C.Psychol) and Chartered Ergonomist (C.ErgHF). He has written and edited over a forty books and over three hundered peer-reviewed
journal papers on applications of the subject. Stanton is a Fellow of the British Psychological Society, a Fellow of The Institute of Ergonomics and Human
Factors and a member of the Institution of Engineering and Technology. He has been published in academic journals including "Nature". He has also helped
organisations design new human-machine interfaces, such as the Adaptive Cruise Control system for Jaguar Cars.
</item 42>

<item 43>
USB
The IEEE 802.3af Power over Ethernet (PoE) standard specifies a more elaborate power negotiation scheme than powered USB. It operates at 48 V DC and can supply
more power (up to 12.95 W, PoE+ 25.5 W) over a cable up to 100 meters compared to USB 2.0, which provides 2.5 W with a maximum cable length of 5 meters. This
has made PoE popular for VoIP telephones, security cameras, wireless access points and other networked devices within buildings. However, USB is cheaper than
PoE provided that the distance is short, and power demand is low.
</item 43>

<item 44>
CP/M-86
CP/M-86 was a version of the CP/M operating system that Digital Research (DR) made for the Intel 8086 and Intel 8088. The system commands are the same as in
CP/M-80. Executable files used the relocatable .CMD file format. Digital Research also produced a multi-user multitasking operating system compatible with
CP/M-86, MP/M-86, which later evolved into Concurrent CP/M-86. When an emulator was added to provide PC DOS compatibility, the system was renamed Concurrent
DOS, which later became Multiuser DOS, of which REAL/32 is the latest incarnation. The DOS Plus, FlexOS, and DR DOS families of operating systems started as
derivations of Concurrent DOS as well.
</item 44>

<item 45>
Screwdriver
Meanwhile, in Portland, Oregon, Henry F. Phillips patented his own invention, an improved version of a deep socket with a cruciform slot, today known as the
Phillips Screw. Phillips offered his screw to the American Screw Company, and after a successful trial on the 1936 Cadillac, it quickly swept through the
American auto industry. With the Industrial Revival at the end of the Great Depression and the upheaval of World War II, the Phillips screw quickly became, and
remains, the most popular screw in the world. A main attraction for the screw was that conventional slotted screwdrivers could also be used on them, which was
not possible with the Robertson Screw.
</item 45>

<item 46>
IPod
The third generation began including a 30-pin dock connector, allowing for FireWire or USB connectivity. This provided better compatibility with non-Apple
machines, as most of them did not have FireWire ports at the time. Eventually Apple began shipping iPods with USB cables instead of FireWire, although the
latter was available separately. As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple discontinued using FireWire for data transfer
(while still allowing for use of FireWire to charge the device) in an attempt to reduce cost and form factor. As of the second-generation iPod Touch and the
fourth-generation iPod Nano, FireWire charging ability has been removed. The second-, third-, and fourth-generation iPod Shuffle uses a single 3.5 mm minijack
phone connector which acts as both a headphone jack and a data port for the dock.
</item 46>

<item 47>
USB
A group of seven companies began the development of USB in 1994: Compaq, DEC, IBM, Intel, Microsoft, NEC, and Nortel. The goal was to make it fundamentally
easier to connect external devices to PCs by replacing the multitude of connectors at the back of PCs, addressing the usability issues of existing interfaces,
and simplifying software configuration of all devices connected to USB, as well as permitting greater data rates for external devices. A team including Ajay
Bhatt worked on the standard at Intel; the first integrated circuits supporting USB were produced by Intel in 1995.
</item 47>

<item 48>
National Maximum Speed Law
The National Maximum Speed Law (NMSL) in the United States was a provision of the Federal 1974 Emergency Highway Energy Conservation Act that prohibited speed
limits higher than 55 miles per hour (90 km / h). It was drafted in response to oil price spikes and supply disruptions during the 1973 oil crisis.
</item 48>

<item 49>
Windows 98
The release of Windows 98 was preceded by a notable press demonstration at COMDEX in April 1998. Microsoft CEO Bill Gates was highlighting the operating
system's ease of use and enhanced support for Plug and Play (PnP). However, when presentation assistant Chris Capossela hot plugged a USB scanner in, the
operating system crashed, displaying a Blue Screen of Death. Bill Gates remarked after derisive applause and cheering from the audience, "That must be why we're
not shipping Windows 98 yet." Video footage of this event became a popular Internet phenomenon.
</item 49>

<item 50>
I/O Controller Hub
I/O Controller Hub (ICH) is a family of Intel southbridge microchips used to manage data communications between a CPU and a motherboard, specifically Intel
chipsets based on the Intel Hub Architecture. It is designed to be paired with a second support chip known as a northbridge. As with any other southbridge, the
ICH is used to connect and control peripheral devices.
</item 50>
=== END ITEM id=15cc708452eb3eb9 ===
