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

This file has 6 items.

=== ITEM id=ff4511c68ea31d60 ===
Gold sentences and facts:
Sentence 0: Various LGBT publications serve the city's large LGBT (lesbian, gay, bisexual and transgender) community such as The Rainbow Times, the only minority and lesbian-owned LGBT newsmagazine. Founded in 2006, The Rainbow Times is now based out of Boston, but serves all of New England.
  Fact 0.0: Various LGBT publications serve the city's large LGBT community.
  Fact 0.1: LGBT stands for lesbian, gay, bisexual and transgender.
  Fact 0.2: The Rainbow Times is an LGBT publication.
  Fact 0.3: The Rainbow Times is the only minority and lesbian-owned LGBT newsmagazine.
  Fact 0.4: The Rainbow Times was founded in 2006.
  Fact 0.5: The Rainbow Times is now based out of Boston.
  Fact 0.6: The Rainbow Times serves all of New England.
Sentence 1: Other Puritans were convinced that New England could provide a religious refuge, and the enterprise was reorganized as the Massachusetts Bay Company. In March 1629, it succeeded in obtaining from King Charles a royal charter for the establishment of the Massachusetts Bay Colony. In 1630, the first ships of the Great Puritan Migration sailed to the New World, led by John Winthrop.
  Fact 1.0: Other Puritans were convinced that New England could provide a religious refuge.
  Fact 1.1: The enterprise was reorganized as the Massachusetts Bay Company.
  Fact 1.2: In March 1629, the Massachusetts Bay Company succeeded in obtaining a royal charter from King Charles.
  Fact 1.3: The royal charter was for the establishment of the Massachusetts Bay Colony.
  Fact 1.4: In 1630, the first ships of the Great Puritan Migration sailed to the New World.
  Fact 1.5: The first ships of the Great Puritan Migration were led by John Winthrop.
Sentence 2: As the Reformers wanted all members of the church to be able to read the Bible, education on all levels got a strong boost. By the middle of the eighteenth century, the literacy rate in England was about 60 per cent, in Scotland 65 per cent, and in Sweden eight of ten men and women were able to read and to write. Colleges and universities were founded. For example, the Puritans who established Massachusetts Bay Colony in 1628 founded Harvard College only eight years later. About a dozen other colleges followed in the 18th century, including Yale (1701). Pennsylvania also became a centre of learning.
  Fact 2.0: The Reformers wanted all members of the church to be able to read the Bible.
  Fact 2.1: Education on all levels got a strong boost.
  Fact 2.2: By the middle of the eighteenth century, the literacy rate in England was about 60 per cent.
  Fact 2.3: By the middle of the eighteenth century, the literacy rate in Scotland was 65 per cent.
  Fact 2.4: By the middle of the eighteenth century, in Sweden eight of ten men and women were able to read and to write.
  Fact 2.5: Colleges and universities were founded.
  Fact 2.6: The Puritans who established Massachusetts Bay Colony in 1628 founded Harvard College only eight years later.
  Fact 2.7: About a dozen other colleges followed in the 18th century.
  Fact 2.8: Yale (1701) was among the colleges that followed in the 18th century.
  Fact 2.9: Pennsylvania also became a centre of learning.

Retrieved items:
<item 1>
Harvard University
Harvard was formed in 1636 by vote of the Great and General Court of the Massachusetts Bay Colony. It was initially called "New College" or "the college at New
Towne". In 1638, the college became home for North America's first known printing press, carried by the ship John of London. In 1639, the college was renamed
Harvard College after deceased clergyman John Harvard, who was an alumnus of the University of Cambridge. He had left the school £779 and his library of some
400 books. The charter creating the Harvard Corporation was granted in 1650.
</item 1>

<item 2>
First university in the United States
Harvard University calls itself ``the oldest institution of higher learning in the United States ''and this claim is rarely challenged. It is possible to
disagree what year should be taken as Harvard's`` real'' founding date (Harvard uses the earliest possible one, 1636, when the institution was chartered by the
Massachusetts Bay Colony). However, Harvard has operated since 1650 under the same corporation, the ``President and Fellows of Harvard College ''; it thus has
an unbroken institutional history dating back to the mid seventeenth century (an official Harvard web page for the School of Engineering and Applied Sciences
claims,`` Founded in 1636, Harvard is America's oldest university'').
</item 2>

<item 3>
Joseph Fort Newton
He was born in Decatur, Texas, the son of a Baptist minister turned attorney. He attended Southern Baptist Seminary, and Harvard University. While at Harvard he
studied under William James. Newton held the honorary degrees of Doctor of Hebrew Literature (Coe College, 1912), Doctor of Divinity (Tufts University, 1919),
Doctor of Humane Letters (Hobart and William Smith Colleges, 1926), and Doctor of Laws (Temple University, 1929).
</item 3>

<item 4>
Protestantism
As the Reformers wanted all members of the church to be able to read the Bible, education on all levels got a strong boost. By the middle of the eighteenth
century, the literacy rate in England was about 60 per cent, in Scotland 65 per cent, and in Sweden eight of ten men and women were able to read and to write.
Colleges and universities were founded. For example, the Puritans who established Massachusetts Bay Colony in 1628 founded Harvard College only eight years
later. About a dozen other colleges followed in the 18th century, including Yale (1701). Pennsylvania also became a centre of learning.
</item 4>

<item 5>
Boston
Various LGBT publications serve the city's large LGBT (lesbian, gay, bisexual and transgender) community such as The Rainbow Times, the only minority and
lesbian-owned LGBT newsmagazine. Founded in 2006, The Rainbow Times is now based out of Boston, but serves all of New England.
</item 5>

<item 6>
Boston
Boston has been a noted religious center from its earliest days. The Roman Catholic Archdiocese of Boston serves nearly 300 parishes and is based in the
Cathedral of the Holy Cross (1875) in the South End, while the Episcopal Diocese of Massachusetts, with the Cathedral Church of St. Paul (1819) as its episcopal
seat, serves just under 200 congregations. Unitarian Universalism has its headquarters on Beacon Hill. The Christian Scientists are headquartered in Back Bay at
the Mother Church (1894). The oldest church in Boston is First Church in Boston, founded in 1630. King's Chapel, the city's first Anglican church, was founded
in 1686 and converted to Unitarianism in 1785. Other churches include Christ Church (better known as Old North Church, 1723), the oldest church building in the
city, Trinity Church (1733), Park Street Church (1809), Old South Church (1874), Jubilee Christian Church and Basilica and Shrine of Our Lady of Perpetual Help
on Mission Hill (1878).
</item 6>

<item 7>
African Meeting House
The façade of the African Meeting House is an adaptation of a design for a townhouse published by Boston architect Asher Benjamin. In addition to its religious
and educational activities, the meeting house became a place for celebrations and political and anti-slavery meetings. The African Meeting House was remodeled
by the congregation in the 1850s.
</item 7>

<item 8>
Ronald S. Sullivan Jr.
Ronald S. Sullivan Jr. (born December 12, 1966 in Gary, Indiana) is a law professor at Harvard Law School. Sullivan graduated Phi Beta Kappa from Morehouse
College in 1989 and received his Juris Doctor from Harvard Law School in 1994. Prior to joining the Harvard Law School faculty, Sullivan served as the Director
of the Public Defender Service for the District of Columbia.
</item 8>

<item 9>
Harvard University
The Harvard University Library System is centered in Widener Library in Harvard Yard and comprises nearly 80 individual libraries holding over 18 million
volumes. According to the American Library Association, this makes it the largest academic library in the United States, and one of the largest in the world.
Cabot Science Library, Lamont Library, and Widener Library are three of the most popular libraries for undergraduates to use, with easy access and central
locations. There are rare books, manuscripts and other special collections throughout Harvard's libraries; Houghton Library, the Arthur and Elizabeth
Schlesinger Library on the History of Women in America, and the Harvard University Archives consist principally of rare and unique materials. America's oldest
collection of maps, gazetteers, and atlases both old and new is stored in Pusey Library and open to the public. The largest collection of East-Asian language
material outside of East Asia is held in the Harvard-Yenching Library.
</item 9>

<item 10>
History of the Puritans in North America
Other Puritans were convinced that New England could provide a religious refuge, and the enterprise was reorganized as the Massachusetts Bay Company. In March
1629, it succeeded in obtaining from King Charles a royal charter for the establishment of the Massachusetts Bay Colony. In 1630, the first ships of the Great
Puritan Migration sailed to the New World, led by John Winthrop.
</item 10>

<item 11>
Frank Boyden
Frank Boyden attended Amherst College, and graduated with the class of 1902. Soon after graduation Boyden secured a position as headmaster of Deerfield Academy,
at that time a public school, largely financed by the town of Deerfield, with an enrollment of fourteen boys and girls. Boyden's style of leadership was
characterized by strong personal relations with the boys, largely built through competitive sports teams. His mentorship of students became the characteristic
elan of the school. Boyden kept his desk in the hallway of the Main Building so as to keep the pulse of the school. As headmaster, he became known for taking in
students who had been expelled from other schools. Boyden, who had seen his work at the school as a steppingstone to law school, remained the school's
headmaster for sixty-six years. Through the years Deerfield joined the ranks of elite private schools such as Exeter and Andover.
</item 11>

<item 12>
William Alfred
William Alfred (August 16, 1922 – May 20, 1999) was a playwright and Professor of English literature at Harvard University. He was born in Brooklyn, New York,
and served in the Army tank corps and quartermaster's corps in World War II. He received a B.A. from Brooklyn College in 1948, and received an M.A. in English
from Harvard in 1949. He earned his Ph.D. at Harvard in 1954. He began teaching at Harvard that same year and was appointed full professor in 1963, and in 1980
named Abbott Lawrence Lowell Professor of the Humanities. He retired in 1991.
</item 12>

<item 13>
History of the Puritans in North America
The Great Migration of Puritans to New England was primarily an exodus of families. Between 1630 and 1640, over 13,000 men, women, and children sailed to
Massachusetts. The religious and political factors behind the Great Migration influenced the demographics of the emigrants. Groups of young men seeking economic
success predominated the Virginia colonies, whereas Puritan ships were laden with ``ordinary ''people, old and young, families as well as individuals. Just a
quarter of the emigrants were in their twenties when they boarded ship in the 1630s, making young adults a minority in New England settlements. The New World
Puritan population was more of a cross section in age of English population than those of other colonies. This meant that the Massachusetts Bay Colony retained
a relatively normal population composition. In the colony of Virginia, the ratio of colonist men to women was 4: 1 in early decades and at least 2: 1 in later
decades, and only limited intermarriage took place with Indian women.
</item 13>

<item 14>
Perry Belmont
He attended Everest Military Academy in Hamden, Connecticut; and graduated from Harvard College in 1872; attended the law school in the University of Berlin;
and graduated from the Columbia Law School in 1876. He was admitted to the bar that same year.
</item 14>

<item 15>
Harvard University
Established originally by the Massachusetts legislature and soon thereafter named for John Harvard (its first benefactor), Harvard is the United States' oldest
institution of higher learning, and the Harvard Corporation (formally, the President and Fellows of Harvard College) is its first chartered corporation.
Although never formally affiliated with any denomination, the early College primarily trained Congregationalist and Unitarian clergy. Its curriculum and student
body were gradually secularized during the 18th century, and by the 19th century Harvard had emerged as the central cultural establishment among Boston elites.
Following the American Civil War, President Charles W. Eliot's long tenure (1869–1909) transformed the college and affiliated professional schools into a modern
research university; Harvard was a founding member of the Association of American Universities in 1900. James Bryant Conant led the university through the Great
Depression and World War II and began to reform the curriculum and liberalize admissions after the war. The undergraduate college became coeducational after its
1977 merger with Radcliffe College.
</item 15>

<item 16>
Thomas Harrison (translator)
Thomas Harrison (1555, London – 1631) was an English Puritan scholar, a Vice-Master of Trinity College, Cambridge, and one of the translators for the King James
Version of the Bible.
</item 16>

<item 17>
Huguenots
Barred by the government from settling in New France, Huguenots led by Jessé de Forest, sailed to North America in 1624 and settled instead in the Dutch colony
of New Netherland (later incorporated into New York and New Jersey); as well as Great Britain's colonies, including Nova Scotia. A number of New Amsterdam's
families were of Huguenot origin, often having emigrated as refugees to the Netherlands in the previous century. In 1628 the Huguenots established a
congregation as L'Église française à la Nouvelle-Amsterdam (the French church in New Amsterdam). This parish continues today as L'Eglise du Saint-Esprit, part
of the Episcopal (Anglican) communion, and welcomes Francophone New Yorkers from all over the world. Upon their arrival in New Amsterdam, Huguenots were offered
land directly across from Manhattan on Long Island for a permanent settlement and chose the harbor at the end of Newtown Creek, becoming the first Europeans to
live in Brooklyn, then known as Boschwick, in the neighborhood now known as Bushwick.
</item 17>

<item 18>
Freemasonry
Widespread segregation in 19th- and early 20th-century North America made it difficult for African-Americans to join Lodges outside of Prince Hall jurisdictions
– and impossible for inter-jurisdiction recognition between the parallel U.S. Masonic authorities. By the 1980s, such discrimination was a thing of the past,
and today most U.S. Grand Lodges recognise their Prince Hall counterparts, and the authorities of both traditions are working towards full recognition. The
United Grand Lodge of England has no problem with recognising Prince Hall Grand Lodges. While celebrating their heritage as lodges of black Americans, Prince
Hall is open to all men regardless of race or religion.
</item 18>

<item 19>
Huguenots
In the early years, many Huguenots also settled in the area of present-day Charleston, South Carolina. In 1685, Rev. Elie Prioleau from the town of Pons in
France, was among the first to settle there. He became pastor of the first Huguenot church in North America in that city. After the Revocation of the Edict of
Nantes in 1685, several Huguenot families of Norman and Carolingian nobility and descent, including Edmund Bohun of Suffolk England from the Humphrey de Bohun
line of French royalty descended from Charlemagne, Jean Postell of Dieppe France, Alexander Pepin, Antoine Poitevin of Orsement France, and Jacques de Bordeaux
of Grenoble, immigrated to the Charleston Orange district. They were very successful at marriage and property speculation. After petitioning the British Crown
in 1697 for the right to own land in the Baronies, they prospered as slave owners on the Cooper, Ashepoo, Ashley and Santee River plantations they purchased
from the British Landgrave Edmund Bellinger. Some of their descendants moved into the Deep South and Texas, where they developed new plantations.
</item 19>

<item 20>
British Empire
England's first permanent settlement in the Americas was founded in 1607 in Jamestown, led by Captain John Smith and managed by the Virginia Company. Bermuda
was settled and claimed by England as a result of the 1609 shipwreck there of the Virginia Company's flagship, and in 1615 was turned over to the newly formed
Somers Isles Company. The Virginia Company's charter was revoked in 1624 and direct control of Virginia was assumed by the crown, thereby founding the Colony of
Virginia. The London and Bristol Company was created in 1610 with the aim of creating a permanent settlement on Newfoundland, but was largely unsuccessful. In
1620, Plymouth was founded as a haven for puritan religious separatists, later known as the Pilgrims. Fleeing from religious persecution would become the motive
of many English would-be colonists to risk the arduous trans-Atlantic voyage: Maryland was founded as a haven for Roman Catholics (1634), Rhode Island (1636) as
a colony tolerant of all religions and Connecticut (1639) for Congregationalists. The Province of Carolina was founded in 1663.
</item 20>
=== END ITEM id=ff4511c68ea31d60 ===

=== ITEM id=4df7d90938ca19a1 ===
Gold sentences and facts:
Sentence 0: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 0.0: Rumors of the discovery of gold were confirmed in March 1848.
  Fact 0.1: Samuel Brannan was a San Francisco newspaper publisher and merchant.
  Fact 0.2: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 0.3: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 0.4: Brannan shouted 'Gold! Gold! Gold from the American River!'
Sentence 1: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 1.0: Rio Linda High School is located in Rio Linda, Sacramento, CA.
  Fact 1.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 1.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 1.3: Rio Linda High School was formerly part of the Grant Unified School District.
Sentence 2: The climate of the United States varies due to differences in latitude, and a range of geographic features, including mountains and deserts. West of the 100th meridian, much of the US is semi-arid to desert in the far southwestern US, and Mediterranean along the California coast. East of the 100th meridian, the climate is humid continental in the northern areas east through New England, to humid subtropical in the Gulf and South Atlantic regions. Southern Florida is tropical, as is Hawaii and the US Virgin Islands. Higher - elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine. The West Coast areas in coastal Oregon and Washington are oceanic climate. The state of Alaska, on the northwestern corner of the North American continent, is largely subarctic climate, but with a subpolar oceanic climate in the southeast (Alaska Panhandle), southwestern peninsula and Aleutian Islands.
  Fact 2.0: The climate of the United States varies due to differences in latitude and a range of geographic features, including mountains and deserts.
  Fact 2.1: West of the 100th meridian, much of the US is semi-arid to desert in the far southwestern US.
  Fact 2.2: West of the 100th meridian, the California coast has a Mediterranean climate.
  Fact 2.3: East of the 100th meridian, the climate is humid continental in the northern areas east through New England.
  Fact 2.4: East of the 100th meridian, the climate is humid subtropical in the Gulf and South Atlantic regions.
  Fact 2.5: Southern Florida is tropical.
  Fact 2.6: Hawaii is tropical.
  Fact 2.7: The US Virgin Islands are tropical.
  Fact 2.8: Higher-elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine.
  Fact 2.9: The West Coast areas in coastal Oregon and Washington have an oceanic climate.
  Fact 2.10: The state of Alaska, on the northwestern corner of the North American continent, is largely subarctic.
  Fact 2.11: The southeast of Alaska (the Alaska Panhandle), the southwestern peninsula, and the Aleutian Islands have a subpolar oceanic climate.
Sentence 3: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 3.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr.
  Fact 3.1: Sacramento was founded in 1848.
  Fact 3.2: Sacramento was founded around an embarcadero.
  Fact 3.3: John Sutter, Sr. constructed the embarcadero a few years prior to the founding of Sacramento.
  Fact 3.4: The embarcadero was at the confluence of the American and Sacramento Rivers.

Retrieved items:
<item 1>
Geography of the United States
The United States shares land borders with Canada (to the north) and Mexico (to the south), and a territorial water border with Russia in the northwest, and two
territorial water borders in the southeast between Florida and Cuba, and Florida and the Bahamas. The contiguous forty-eight states are otherwise bounded by the
Pacific Ocean on the west, the Atlantic Ocean on the east, and the Gulf of Mexico to the southeast. Alaska borders the Pacific Ocean to the south, the Bering
Strait to the west, and the Arctic Ocean to the north, while Hawaii lies far to the southwest of the mainland in the Pacific Ocean.
</item 1>

<item 2>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 2>

<item 3>
Climate of the United States
The climate of the United States varies due to differences in latitude, and a range of geographic features, including mountains and deserts. West of the 100th
meridian, much of the US is semi-arid to desert in the far southwestern US, and Mediterranean along the California coast. East of the 100th meridian, the
climate is humid continental in the northern areas east through New England, to humid subtropical in the Gulf and South Atlantic regions. Southern Florida is
tropical, as is Hawaii and the US Virgin Islands. Higher - elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine. The
West Coast areas in coastal Oregon and Washington are oceanic climate. The state of Alaska, on the northwestern corner of the North American continent, is
largely subarctic climate, but with a subpolar oceanic climate in the southeast (Alaska Panhandle), southwestern peninsula and Aleutian Islands.
</item 3>

<item 4>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 4>

<item 5>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 5>

<item 6>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 6>

<item 7>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 7>

<item 8>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 8>

<item 9>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 9>

<item 10>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 10>
=== END ITEM id=4df7d90938ca19a1 ===

=== ITEM id=27b06be0a11f0ccd ===
Gold sentences and facts:
Sentence 0: Gagosian is a contemporary art gallery owned and directed by Larry Gagosian. The gallery exhibits some of the most influential artists of the 20th and 21st centuries. There are 16 gallery spaces: five in New York; three in London; two in Paris; one each in Basel, Beverly Hills, San Francisco, Rome, Athens, Geneva and Hong Kong.
  Fact 0.0: Gagosian is a contemporary art gallery.
  Fact 0.1: Gagosian is owned and directed by Larry Gagosian.
  Fact 0.2: The Gagosian gallery exhibits some of the most influential artists of the 20th and 21st centuries.
  Fact 0.3: There are 16 Gagosian gallery spaces.
  Fact 0.4: Five Gagosian gallery spaces are in New York.
  Fact 0.5: Three Gagosian gallery spaces are in London.
  Fact 0.6: Two Gagosian gallery spaces are in Paris.
  Fact 0.7: One Gagosian gallery space each is in Basel, Beverly Hills, San Francisco, Rome, Athens, Geneva and Hong Kong.
Sentence 1: The Final Testament of the Holy Bible is a novel written by James Frey, published by Gagosian Gallery in 2011. The book is published in the UK by John Murray with the shortened title "The Final Testament".
  Fact 1.0: The Final Testament of the Holy Bible is a novel written by James Frey.
  Fact 1.1: The Final Testament of the Holy Bible was published by Gagosian Gallery in 2011.
  Fact 1.2: The book is published in the UK by John Murray.
  Fact 1.3: The UK edition has the shortened title "The Final Testament".

Retrieved items:
<item 1>
The Final Testament of the Holy Bible
The Final Testament of the Holy Bible is a novel written by James Frey, published by Gagosian Gallery in 2011. The book is published in the UK by John Murray
with the shortened title "The Final Testament".
</item 1>

<item 2>
Bible translations into English
The first complete Roman Catholic Bible in English was the Douay -- Rheims Bible, of which the New Testament portion was published in Rheims in 1582 and the Old
Testament somewhat later in Douay in Gallicant Flanders. The Old Testament was completed by the time the New Testament was published, but due to extenuating
circumstances and financial issues was not published until nearly three decades later, in two editions, the first released in 1609, and the rest of the OT in
1610. In this version, the seven deuterocanonical books are mingled with the other books, rather than kept separate in an appendix.
</item 2>

<item 3>
Graph query row:
organization: Gagosian Gallery
founder: None
founding_relationship: None
relationship: RELATED_TO
connected_entity: Larry Gagosian
</item 3>

<item 4>
Thomas Harrison (translator)
Thomas Harrison (1555, London – 1631) was an English Puritan scholar, a Vice-Master of Trinity College, Cambridge, and one of the translators for the King James
Version of the Bible.
</item 4>

<item 5>
Christoph Froschauer
Christoph Froschauer (ca. 1490 – 1 April 1564) was the first printer in Zurich, notably for printing the Froschauer Bible, the Zwinglian Bible translation. His
workshop is the nucleus of the Orell Füssli publishing house.
</item 5>

<item 6>
Johannes Schüssler
The first edition of any of the works of Josephus consists of the fourth-century Latin translation of The Jewish War ascribed to Rufinus, and the sixth-century
translation of the Jewish Antiquities made at the behest of Cassiodorus. Printed only 14 years after Gutenberg's Bible, it is the first dated book of the
printer J. Schüssler in Augsburg.
</item 6>

<item 7>
Bible translations into English
Other early printed versions were the Geneva Bible (1560), notable for being the first Bible divided into verses; the Bishop's Bible (1568), which was an
attempt by Elizabeth I to create a new authorised version; and the Authorized King James Version of 1611.
</item 7>

<item 8>
Bible translations into English
Early Modern English Bible translations are of between about 1500 and 1800, the period of Early Modern English. This, the first major period of Bible
translation into the English language, began with the introduction of the Tyndale Bible. The first complete edition of his New Testament was in 1526. Tyndale
used the Greek and Hebrew texts of the New Testament (NT) and Old Testament (OT) in addition to Jerome's Latin translation. He was the first translator to use
the printing press -- this enabled the distribution of several thousand copies of his New Testament translation throughout England. Tyndale did not complete his
Old Testament translation. The first printed English translation of the whole bible was produced by Miles Coverdale in 1535, using Tyndale's work together with
his own translations from the Latin Vulgate or German text. After much scholarly debate it is concluded that this was printed in Antwerp and the colophon gives
the date as 4th October 1535. This first edition was adapted by Coverdale for his first ``authorised version '', known as the Great Bible, of 1539.
</item 8>

<item 9>
King James Version
The King James Version (KJV), also known as the King James Bible (KJB) or simply the Authorized Version (AV), is an English translation of the Christian Bible
for the Church of England, begun in 1604 and completed / published in 1611. The books of the King James Version include the 39 books of the Old Testament, an
intertestamental section containing 14 books of the Apocrypha, and the 27 books of the New Testament.
</item 9>

<item 10>
James Kleist
Kleist joined with Joseph Lilly, C.M., to produce a more modern English translation of the Bible than the Douai Bible then in common usage among Catholics.
Under their editorship the work was laid to produce to the "Kleist-Lilly" translation, published posthumously in 1954, although work was completed by Christmas
1948. It never gained widespread acceptance, though, and was later totally supplanted by the translations produced by the Confraternity of Christian Doctrine,
which culminated in the publication of the New American Bible in 1970.
</item 10>
=== END ITEM id=27b06be0a11f0ccd ===

=== ITEM id=4be1faf60873f703 ===
Gold sentences and facts:
Sentence 0: Fort Davis has the highest elevation above sea level of any county seat in Texas; the elevation is 5,050 feet.
  Fact 0.0: Fort Davis has the highest elevation above sea level of any county seat in Texas.
  Fact 0.1: The elevation of Fort Davis is 5,050 feet.
Sentence 1: Dell was listed at number 51 in the Fortune 500 list, until 2014. After going private in 2013, the newly confidential nature of its financial information prevents the company from being ranked by Fortune. In 2014 it was the third largest PC vendor in the world after Lenovo and HP. Dell is currently the #1 shipper of PC monitors in the world. Dell is the sixth largest company in Texas by total revenue, according to Fortune magazine. It is the second largest non-oil company in Texas – behind AT&T – and the largest company in the Greater Austin area. It was a publicly traded company (NASDAQ: DELL), as well as a component of the NASDAQ-100 and S&P 500, until it was taken private in a leveraged buyout which closed on October 30, 2013.
  Fact 1.0: Dell was listed at number 51 in the Fortune 500 list until 2014.
  Fact 1.1: After going private in 2013, Dell's newly confidential financial information prevents the company from being ranked by Fortune.
  Fact 1.2: In 2014 Dell was the third largest PC vendor in the world, after Lenovo and HP.
  Fact 1.3: Dell is currently the #1 shipper of PC monitors in the world.
  Fact 1.4: Dell is the sixth largest company in Texas by total revenue, according to Fortune magazine.
  Fact 1.5: Dell is the second largest non-oil company in Texas, behind AT&T.
  Fact 1.6: Dell is the largest company in the Greater Austin area.
  Fact 1.7: Dell was a publicly traded company (NASDAQ: DELL).
  Fact 1.8: Dell was a component of the NASDAQ-100 and S&P 500 until it was taken private.
  Fact 1.9: Dell was taken private in a leveraged buyout which closed on October 30, 2013.

Retrieved items:
<item 1>
Dell
Dell was listed at number 51 in the Fortune 500 list, until 2014. After going private in 2013, the newly confidential nature of its financial information
prevents the company from being ranked by Fortune. In 2014 it was the third largest PC vendor in the world after Lenovo and HP. Dell is currently the #1 shipper
of PC monitors in the world. Dell is the sixth largest company in Texas by total revenue, according to Fortune magazine. It is the second largest non-oil
company in Texas – behind AT&T – and the largest company in the Greater Austin area. It was a publicly traded company (NASDAQ: DELL), as well as a component of
the NASDAQ-100 and S&P 500, until it was taken private in a leveraged buyout which closed on October 30, 2013.
</item 1>

<item 2>
Dell
Dell previously had its headquarters in the Arboretum complex in northern Austin, Texas. In 1989 Dell occupied 127,000 square feet (11,800 m2) in the Arboretum
complex. In 1990, Dell had 1,200 employees in its headquarters. In 1993, Dell submitted a document to Round Rock officials, titled "Dell Computer Corporate
Headquarters, Round Rock, Texas, May 1993 Schematic Design." Despite the filing, during that year the company said that it was not going to move its
headquarters. In 1994, Dell announced that it was moving most of its employees out of the Arboretum, but that it was going to continue to occupy the top floor
of the Arboretum and that the company's official headquarters address would continue to be the Arboretum. The top floor continued to hold Dell's board room,
demonstration center, and visitor meeting room. Less than one month prior to August 29, 1994, Dell moved 1,100 customer support and telephone sales employees to
Round Rock. Dell's lease in the Arboretum had been scheduled to expire in 1994.
</item 2>

<item 3>
Oklahoma
According to Forbes magazine, Oklahoma City-based Devon Energy Corporation, Chesapeake Energy Corporation, and SandRidge Energy Corporation are the largest
private oil-related companies in the nation, and all of Oklahoma's Fortune 500 companies are energy-related. Tulsa's ONEOK and Williams Companies are the
state's largest and second-largest companies respectively, also ranking as the nation's second and third-largest companies in the field of energy, according to
Fortune magazine. The magazine also placed Devon Energy as the second-largest company in the mining and crude oil-producing industry in the nation, while
Chesapeake Energy ranks seventh respectively in that sector and Oklahoma Gas & Electric ranks as the 25th-largest gas and electric utility company.
</item 3>

<item 4>
Dell
Dell assembled computers for the EMEA market at the Limerick facility in the Republic of Ireland, and once employed about 4,500 people in that country. Dell
began manufacturing in Limerick in 1991 and went on to become Ireland's largest exporter of goods and its second-largest company and foreign investor. On
January 8, 2009, Dell announced that it would move all Dell manufacturing in Limerick to Dell's new plant in the Polish city of Łódź by January 2010. European
Union officials said they would investigate a €52.7million aid package the Polish government used to attract Dell away from Ireland. European Manufacturing
Facility 1 (EMF1, opened in 1990) and EMF3 form part of the Raheen Industrial Estate near Limerick. EMF2 (previously a Wang facility, later occupied by
Flextronics, situated in Castletroy) closed in 2002,[citation needed] and Dell Inc. has consolidated production into EMF3 (EMF1 now[when?] contains only
offices). Subsidies from the Polish government did keep Dell for a long time.
</item 4>

<item 5>
List of U.S. states by the number of billionaires
Rank State / Region Number of billionaires California 124 New York 93 Florida 44 5 Illinois 17 Texas 48 5 Connecticut 17 7 Washington 13 11 Pennsylvania 10 15
Wisconsin 9 13 Arizona 9 25 Virginia 5 23 Minnesota 5 9 Colorado 10 10 Massachusetts 10 29 North Carolina 16 Wyoming 9 33 Hawaii 51 Washington, D.C. 8 Michigan
11 12 Tennessee 10 19 New Jersey 8 14 Georgia (U.S. state) 9 24 Oklahoma 5 45 Alaska 0 38 New Hampshire 21 Ohio 6 32 Oregon 22 Arkansas 5 17 Maryland 8 42 Utah
26 Indiana 31 Nebraska 50 Vermont 0 27 Montana 30 Kansas 39 Rhode Island 34 Iowa 40 South Carolina 35 Kentucky 20 Missouri 6 36 Louisiana 43 West Virginia 49
North Dakota 0 28 Idaho 18 Nevada 8 37 Maine 41 South Dakota 47 Mississippi 0 48 New Mexico 0 44 Alabama 0 46 Delaware 0 -- Total United States 525
</item 5>

<item 6>
Dell
Subsidies from the Polish government did keep Dell for a long time. After ending assembly in the Limerick plant the Cherrywood Technology Campus in Dublin was
the largest Dell office in the republic with over 1200 people in sales (mainly UK & Ireland), support (enterprise support for EMEA) and research and development
for cloud computing, but no more manufacturing except Dell's Alienware subsidiary, which manufactures PCs in an Athlone, Ireland plant. Whether this facility
will remain in Ireland is not certain. Construction of EMF4 in Łódź, Poland has started[update]: Dell started production there in autumn 2007.
</item 6>

<item 7>
Dell
Dell was the first company to publicly state a timeline for the elimination of toxic polyvinyl chloride (PVC) and brominated flame retardants (BFRs), which it
planned to phase out by the end of 2009. It revised this commitment and now aims to remove these toxics by the end of 2011 but only in its computing products.
In March 2010, Greenpeace activists protested at Dell offices in Bangalore, Amsterdam and Copenhagen calling for Dell’s founder and CEO Michael Dell to ‘drop
the toxics’ and claiming that Dell’s aspiration to be ‘the greenest technology company on the planet’ was ‘hypocritical’. Dell has launched its first products
completely free of PVC and BFRs with the G-Series monitors (G2210 and G2410) in 2009.
</item 7>

<item 8>
Boston
A global city, Boston is placed among the top 30 most economically powerful cities in the world. Encompassing $363 billion, the Greater Boston metropolitan area
has the sixth-largest economy in the country and 12th-largest in the world.
</item 8>

<item 9>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 9>

<item 10>
New York City
Many Fortune 500 corporations are headquartered in New York City, as are a large number of foreign corporations. One out of ten private sector jobs in the city
is with a foreign company. New York City has been ranked first among cities across the globe in attracting capital, business, and tourists. This ability to
attract foreign investment helped New York City top the FDi Magazine American Cities of the Future ranking for 2013.
</item 10>

<item 11>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 11>

<item 12>
Dell
Dell announced a change campaign called "Dell 2.0," reducing the number of employees and diversifying the company's products. While chairman of the board after
relinquishing his CEO position, Michael Dell still had significant input in the company during Rollins' years as CEO. With the return of Michael Dell as CEO,
the company saw immediate changes in operations, the exodus of many senior vice-presidents and new personnel brought in from outside the company. Michael Dell
announced a number of initiatives and plans (part of the "Dell 2.0" initiative) to improve the company's financial performance. These include elimination of
2006 bonuses for employees with some discretionary awards, reduction in the number of managers reporting directly to Michael Dell from 20 to 12, and reduction
of "bureaucracy". Jim Schneider retired as CFO and was replaced by Donald Carty, as the company came under an SEC probe for its accounting practices.
</item 12>

<item 13>
Chihuahua (state)
The state has one city with a population exceeding one million: Ciudad Juárez. Ciudad Juárez is ranked eighth most populous city in the country and Chihuahua
City was ranked 16th most populous in Mexico. Chihuahua (along with Baja California) is the only state in Mexico to have two cities ranked in the top 20 most
populated. El Paso and Ciudad Juárez comprise one of the largest binational metropolitan areas in the world with a combined population of 2.4 million. In fact,
Ciudad Juárez is one of the fastest growing cities in the world in spite of the fact that it is "the most violent zone in the world outside of declared war
zones". For instance, a few years ago the Federal Reserve Bank of Dallas published that in Ciudad Juárez "the average annual growth over the 10-year period
1990–2000 was 5.3 percent. Juárez experienced much higher population growth than the state of Chihuahua and than Mexico as a whole".
</item 13>

<item 14>
Houston
In 2008, Houston received top ranking on Kiplinger's Personal Finance Best Cities of 2008 list, which ranks cities on their local economy, employment
opportunities, reasonable living costs, and quality of life. The city ranked fourth for highest increase in the local technological innovation over the
preceding 15 years, according to Forbes magazine. In the same year, the city ranked second on the annual Fortune 500 list of company headquarters, first for
Forbes magazine's Best Cities for College Graduates, and first on their list of Best Cities to Buy a Home. In 2010, the city was rated the best city for
shopping, according to Forbes.
</item 14>

<item 15>
Dell
Dell service and support brands include the Dell Solution Station (extended domestic support services, previously "Dell on Call"), Dell Support Center (extended
support services abroad), Dell Business Support (a commercial service-contract that provides an industry-certified technician with a lower call-volume than in
normal queues), Dell Everdream Desktop Management ("Software as a Service" remote-desktop management, originally a SaaS company founded by Elon Musk's cousin,
Lyndon Rive, which Dell bought in 2007), and Your Tech Team (a support-queue available to home users who purchased their systems either through Dell's website
or through Dell phone-centers).
</item 15>

<item 16>
Brigham Young University
In 2009, the university's Marriott School of Management received a No. 5 ranking by BusinessWeek for its undergraduate programs, and its MBA program was ranked
by several sources: No. 22 ranking by BusinessWeek, No. 16 by Forbes, and No. 29 by U.S. News & World Report. Among regional schools the MBA program was ranked
No. 1 by The Wall Street Journal's most recent ranking (2007), and it was ranked No. 92 among business schools worldwide in 2009 by Financial Times. For 2009,
the university's School of Accountancy, which is housed within the Marriott School, received two No. 3 rankings for its undergraduate program—one by Public
Accounting Report and the other by U.S. News & World Report. The same two reporting agencies also ranked the school's MAcc program No. 3 and No. 8 in the
nation, respectively. In 2010, an article in the Wall Street Journal listing institutions whose graduates were the top-rated by recruiters ranked BYU No. 11.
Using 2010 fiscal year data, the Association of University Technology Managers ranked BYU No.
</item 16>

<item 17>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 17>

<item 18>
Seattle
In 2005, Forbes ranked Seattle as the most expensive American city for buying a house based on the local income levels. In 2013, however, the magazine ranked
Seattle No. 9 on its list of the Best Places for Business and Careers.
</item 18>

<item 19>
Adam Dell
Adam R. Dell (born January 14, 1970) is an American venture capitalist and is the brother of Michael Dell, the founder of computer manufacturing company Dell
Inc.
</item 19>

<item 20>
Texas
Houston is the most populous city in Texas and the fourth largest in the U.S., while San Antonio is the second most populous in the state and seventh largest in
the U.S. Dallas -- Fort Worth and Greater Houston are the fourth and fifth largest metropolitan statistical areas in the country, respectively. Other major
cities include Austin, the second most populous state capital in the U.S., and El Paso. Texas is nicknamed ``The Lone Star State ''to signify its former status
as an independent republic, and as a reminder of the state's struggle for independence from Mexico. The`` Lone Star'' can be found on the Texas state flag and
on the Texan state seal. The origin of Texas's name is from the word ``Tejas, ''which means`` friends'' in the Caddo language.
</item 20>
=== END ITEM id=4be1faf60873f703 ===

=== ITEM id=b80c66d3380d2721 ===
Gold sentences and facts:
Sentence 0: Vila Franca de Xira () is a municipality in the Lisbon District in Portugal. The population in 2011 was 136,886, in an area of 318.19 km². Situated on both banks of the Tagus River, 32 km north-east of the Portuguese capital Lisbon, settlement in the area dates back to neolithic times, as evidenced by findings in the Cave of Pedra Furada. Vila Franca de Xira is said to have been founded by French followers of Portugal's first king, Afonso Henriques, around 1200.
  Fact 0.0: Vila Franca de Xira is a municipality in the Lisbon District in Portugal.
  Fact 0.1: The population of Vila Franca de Xira in 2011 was 136,886.
  Fact 0.2: Vila Franca de Xira has an area of 318.19 km².
  Fact 0.3: Vila Franca de Xira is situated on both banks of the Tagus River.
  Fact 0.4: Vila Franca de Xira is 32 km north-east of the Portuguese capital Lisbon.
  Fact 0.5: Settlement in the Vila Franca de Xira area dates back to neolithic times.
  Fact 0.6: Evidence of neolithic settlement includes findings in the Cave of Pedra Furada.
  Fact 0.7: Vila Franca de Xira is said to have been founded by French followers of Portugal's first king, Afonso Henriques.
  Fact 0.8: Vila Franca de Xira is said to have been founded around 1200.
Sentence 1: Póvoa de Santa Iria e Forte da Casa is a civil parish in the municipality of Vila Franca de Xira, Portugal. It was formed in 2013 by the merger of the former parishes Póvoa de Santa Iria and Forte da Casa. The population in 2011 was 40,404, in an area of 9.16 km².
  Fact 1.0: Póvoa de Santa Iria e Forte da Casa is a civil parish in the municipality of Vila Franca de Xira, Portugal.
  Fact 1.1: Póvoa de Santa Iria e Forte da Casa was formed in 2013 by the merger of the former parishes Póvoa de Santa Iria and Forte da Casa.
  Fact 1.2: The population of Póvoa de Santa Iria e Forte da Casa in 2011 was 40,404.
  Fact 1.3: Póvoa de Santa Iria e Forte da Casa has an area of 9.16 km².

Retrieved items:
<item 1>
Pola de Siero
Pola de Siero (in Asturian and as official name La Pola Siero, and also known as La Pola colloquially) is a town in the autonomous community of Asturias on the
north coast of the Kingdom of Spain. It is the administrative capital of the municipality (concejo) of Siero. Pola de Siero is located in the centre of
Asturias, approximately 16 km east of the regional Capital Oviedo and 16 km south of Gijón.
</item 1>

<item 2>
Greater Metropolitan Area of Minho
Greater Metropolitan Area of Minho () is a former administrative division in Portugal. Founded in 2004, it consisted of 12 municipalities in the north of the
country: Amares, Barcelos, Braga, Cabeceiras de Basto, Fafe, Guimarães, Póvoa de Lanhoso, Terras de Bouro, Vieira do Minho, Vila Nova de Famalicão, Vila Verde
and Vizela, all of them part of the former Braga District. It was disbanded in 2009, when the intermunicipal communities Ave and Cávado were formed.
</item 2>

<item 3>
Ipiguá
Ipiguá is a municipality in the state of São Paulo, Brazil. The population is 5,022 (2015 est.) in an area of 136 km². Ipiguá is located 20 km from São José do
Rio Preto. The municipality belongs to the Microregion of São José do Rio Preto.
</item 3>

<item 4>
Tancredo Neves, Santa Maria
Tancredo Neves ("Tancredo Neves - Brazilian President") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in west Santa Maria.
</item 4>

<item 5>
Santiago de Cassurrães e Póvoa de Cervães
Santiago de Cassurrães e Póvoa de Cervães is a civil parish in the municipality of Mangualde, Portugal. It was formed in 2013 by the merger of the former
parishes Santiago de Cassurrães and Póvoa de Cervães. The population in 2011 was 1,414, in an area of 30.03 km².
</item 5>

<item 6>
Piaçaca River
Piaçaca River is a river of Amapá state in Brazil. It is a tributary of the Vila Nova River which in turn is part of the Amazon River basin.
</item 6>

<item 7>
Vila Franca de Xira
Vila Franca de Xira () is a municipality in the Lisbon District in Portugal. The population in 2011 was 136,886, in an area of 318.19 km². Situated on both
banks of the Tagus River, 32 km north-east of the Portuguese capital Lisbon, settlement in the area dates back to neolithic times, as evidenced by findings in
the Cave of Pedra Furada. Vila Franca de Xira is said to have been founded by French followers of Portugal's first king, Afonso Henriques, around 1200.
</item 7>

<item 8>
Gouveia, Minas Gerais
Gouveia is a Brazilian municipality located in the center of the state of Minas Gerais. Its population was 11,569 living in a total area of 874 km². The city
belongs to the statistical mesoregion of Jequitinhonha and to the statistical microregion of Diamantina. It became a municipality in 1953.
</item 8>

<item 9>
Diana Bar
Diana Bar is a beach library and gallery in Póvoa de Varzim, Portugal. Before being a public library it was a historic café with the same name. It is located in
the south end of the city's main waterfront avenue, the Banhos Avenue ("Avenida dos Banhos", literally Baths Avenue).
</item 9>

<item 10>
Néria Lúcio Buzatto
Néria Lúcio Buzatto (born January 13, 1980, in Monte Santo de Minas) is a lawyer and politician of Brazil. She is affiliated with the Workers Party (Partido dos
Trabalhadores) (PT). She was a councilor in Patrocinio Paulista, she served for 2 terms and is currently vice mayor of Patrocinio Paulista. She was the first
woman to be elected vice mayor of Patrocinio Paulista and the first African-Brazilian to be councilor and mayor of this town. Her mandate was the year of 2007.
</item 10>

<item 11>
Barizo
Barizo is a fishing town in the northern part of Spain, specifically along the Costa da Morte in the province of A Coruña in the autonomous region of Galicia.
</item 11>

<item 12>
Campestre do Menino Deus
Campestre do Menino Deus ("Campestral of Child God") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in north Santa Maria.
</item 12>

<item 13>
Galicia (Spain)
Being located on the Atlantic coastline, Galicia has a very mild climate for the latitude and the marine influence affects most of the province to various
degrees. In comparison to similar latitudes on the other side of the Atlantic, winters are exceptionally mild, with consistently heavy rainfall. Snow is rare
due to temperatures rarely dropping below freezing. The warmest coastal station of Pontevedra has a yearly mean temperature of 14.8 °C (58.6 °F). Ourense
located somewhat inland is only slightly warmer with 14.9 °C (58.8 °F). Due to its exposed north-westerly location, the climate is still very cool by Spanish
standards. In coastal areas summers are temperered, averaging around 25 °C (77 °F) in Vigo. Temperatures are further cooler in A Coruña, with a subdued 22.8 °C
(73.0 °F) normal. Temperatures do however soar in inland areas such as Ourense, where days above 30 °C (86 °F) are very regular.
</item 13>

<item 14>
Santa Sofía, Boyacá
Santa Sofía is a town and municipality in the Department of Boyacá, part of the subregion of the Ricaurte Province, Colombia. The urban centre of Santa Sofía is
located at an altitude of on the Altiplano Cundiboyacense, with the highest elevated parts of the municipality, that have a páramo ecosystem, reaching . Santa
Sofía borders Moniquirá in the north, Gachantivá in the west, Villa de Leyva in the southeast, Sutamarchán in the south, Saboyá in the southwest, and Puente
Nacional, Santander in the west.
</item 14>

<item 15>
Póvoa de Santa Iria e Forte da Casa
Póvoa de Santa Iria e Forte da Casa is a civil parish in the municipality of Vila Franca de Xira, Portugal. It was formed in 2013 by the merger of the former
parishes Póvoa de Santa Iria and Forte da Casa. The population in 2011 was 40,404, in an area of 9.16 km².
</item 15>

<item 16>
Sobrado, A Pobra de Trives
Sobrado (San Salvador) is a parish in A Pobra de Trives municipality, Ourense province, Galicia region of north-west Spain. It lies towards the north-east of
the province.
</item 16>

<item 17>
São Pedro de Alva e São Paio do Mondego
São Pedro de Alva e São Paio do Mondego is a civil parish in the municipality of Penacova, Portugal. It was formed in 2013 by the merger of the former parishes
São Pedro de Alva and São Paio do Mondego. The population in 2011 was 1,818, in an area of 37.94 km².
</item 17>

<item 18>
Urriés
Urriés is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 59
inhabitants.
</item 18>

<item 19>
Santo Antônio da Alegria
Santo Antônio da Alegria is a municipality in the northern part of the state of São Paulo in Brazil. The population is 6,739 (2015 est.) in an area of 310.29
km². The elevation is 791 m. A neighboring municipality is São Sebastião do Paraíso in Minas Gerais to the northeast.
</item 19>

<item 20>
Potes
Potes is a municipality in the autonomous community of Cantabria in Spain. It is the capital of the Comarca of Liébana and is located in the centre of it. It is
bordered to the north by Cillorigo de Liébana, to the west by Camaleño, to the south by Vega de Liébana and to the east by Cabezón de Liébana.
</item 20>
=== END ITEM id=b80c66d3380d2721 ===

=== ITEM id=bf76884b5ad60417 ===
Gold sentences and facts:
Sentence 0: Other capital crimes include: the use of a weapon of mass destruction resulting in death, espionage, terrorism, certain violations of the Geneva Conventions that result in the death of one or more persons, and treason at the federal level; aggravated rape in Louisiana, Florida, and Oklahoma; extortionate kidnapping in Oklahoma; aggravated kidnapping in Georgia, Idaho, Kentucky and South Carolina; aircraft hijacking in Alabama and Mississippi; assault by an escaping capital felon in Colorado; armed robbery in Georgia; drug trafficking resulting in a person's death in Florida; train wrecking which leads to a person's death, and perjury which leads to a person's death in California, Colorado, Idaho and Nebraska.
  Fact 0.0: Other capital crimes include the use of a weapon of mass destruction resulting in death.
  Fact 0.1: Other capital crimes include espionage.
  Fact 0.2: Other capital crimes include terrorism.
  Fact 0.3: Other capital crimes include certain violations of the Geneva Conventions that result in the death of one or more persons.
  Fact 0.4: Other capital crimes include treason at the federal level.
  Fact 0.5: Aggravated rape is a capital crime in Louisiana, Florida, and Oklahoma.
  Fact 0.6: Extortionate kidnapping is a capital crime in Oklahoma.
  Fact 0.7: Aggravated kidnapping is a capital crime in Georgia, Idaho, Kentucky, and South Carolina.
  Fact 0.8: Aircraft hijacking is a capital crime in Alabama and Mississippi.
  Fact 0.9: Assault by an escaping capital felon is a capital crime in Colorado.
  Fact 0.10: Armed robbery is a capital crime in Georgia.
  Fact 0.11: Drug trafficking resulting in a person's death is a capital crime in Florida.
  Fact 0.12: Train wrecking which leads to a person's death is a capital crime in California, Colorado, Idaho, and Nebraska.
  Fact 0.13: Perjury which leads to a person's death is a capital crime in California, Colorado, Idaho, and Nebraska.
Sentence 1: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 1.0: Atlanta is the largest municipality by population in Georgia.
  Fact 1.1: Atlanta has 420,003 residents.
  Fact 1.2: Edge Hill is the smallest municipality by population in Georgia.
  Fact 1.3: Edge Hill has 24 residents.
  Fact 1.4: Augusta is the largest municipality by land area in Georgia.
  Fact 1.5: Augusta is a consolidated city-county.
  Fact 1.6: Augusta spans 302.47 sq mi (783.4 km).
  Fact 1.7: Edge Hill and Santa Claus are tied for the smallest municipality by land area in Georgia.
  Fact 1.8: Edge Hill spans 0.18 sq mi (0.47 km).
  Fact 1.9: Santa Claus spans 0.18 sq mi (0.47 km).
Sentence 2: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 2.0: Alpena Power Company is a public utility company.
  Fact 2.1: Alpena Power Company provides electricity to most of Alpena County, Michigan.
  Fact 2.2: Alpena Power Company provides electricity to southeastern Presque Isle County.
  Fact 2.3: Alpena Power Company provides electricity to the village of Hillman, in Montmorency County.
  Fact 2.4: The headquarters of Alpena Power Company are located in Alpena, Michigan.
  Fact 2.5: Alpena Power Company was founded in 1881.
  Fact 2.6: Alpena Power Company was founded by George N. Fletcher.
Sentence 3: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 3.0: Sno*Drift is a rally racing event.
  Fact 3.1: Sno*Drift is held annually in Montmorency County, Michigan.
  Fact 3.2: Sno*Drift has headquarters in Atlanta, Michigan.
  Fact 3.3: Sno*Drift is currently the first Rally America National Rally Championship event of the season.
  Fact 3.4: Sno*Drift is currently organized into three distinct rallies.
  Fact 3.5: One of Sno*Drift's three rallies is the national championship event covering both days of rallying.
  Fact 3.6: Two of Sno*Drift's three rallies are regional rally events, each covering one of the two days.
  Fact 3.7: Competitors may be entered in any or all of Sno*Drift's events simultaneously.

Retrieved items:
<item 1>
Mecklenburg County, North Carolina
Mecklenburg County is a county located on the border in the southwestern part of the state of North Carolina, in the United States. As of the 2010 census, the
population was 919,628. It increased to 1,034,070 as of the 2015 estimate, making it the most populous county in North Carolina and the first county in the
Carolinas to surpass 1 million in population. Its county seat and largest city is Charlotte.
</item 1>

<item 2>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 2>

<item 3>
Oklahoma City
Oklahoma City is the capital and largest city of the state of Oklahoma. The county seat of Oklahoma County, the city ranks 27th among United States cities in
population. The population grew following the 2010 Census, with the population estimated to have increased to 620,602 as of July 2014. As of 2014, the Oklahoma
City metropolitan area had a population of 1,322,429, and the Oklahoma City-Shawnee Combined Statistical Area had a population of 1,459,758 (Chamber of
Commerce) residents, making it Oklahoma's largest metropolitan area. Oklahoma City's city limits extend into Canadian, Cleveland, and Pottawatomie counties,
though much of those areas outside of the core Oklahoma County area are suburban or rural (watershed). The city ranks as the eighth-largest city in the United
States by land area (including consolidated city-counties; it is the largest city in the United States by land area whose government is not consolidated with
that of a county or borough).
</item 3>

<item 4>
Crime in the United States
United States Crime rates * (2016) Violent crimes Homicide 5.3 Robbery 102.8 Aggravated assault 248.5 Total violent crime 386.3 Property crimes Burglary 468.9
Larceny - theft 1,745.0 Motor vehicle theft 236.9 Total property crime 2,450.7 Notes * Number of reported crimes per 100,000 population. Estimated total
population: 323,127,513. In 2013 the FBI modified the definition of rape. Source: Crime in the United States by Volume and Rate per 100,000 Inhabitants, 1997 --
2016 (Table 1)
</item 4>

<item 5>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 5>

<item 6>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 6>

<item 7>
Capital punishment in the United States
Other capital crimes include: the use of a weapon of mass destruction resulting in death, espionage, terrorism, certain violations of the Geneva Conventions
that result in the death of one or more persons, and treason at the federal level; aggravated rape in Louisiana, Florida, and Oklahoma; extortionate kidnapping
in Oklahoma; aggravated kidnapping in Georgia, Idaho, Kentucky and South Carolina; aircraft hijacking in Alabama and Mississippi; assault by an escaping capital
felon in Colorado; armed robbery in Georgia; drug trafficking resulting in a person's death in Florida; train wrecking which leads to a person's death, and
perjury which leads to a person's death in California, Colorado, Idaho and Nebraska.
</item 7>

<item 8>
Colorado Springs, Colorado
Colorado Springs is a home rule municipality that is the largest city by area in Colorado as well as the county seat and the most populous municipality of El
Paso County, Colorado, United States. Colorado Springs is located in the east central portion of the state. It is situated on Fountain Creek and is located 60
miles (97 km) south of the Colorado State Capitol in Denver.
</item 8>

<item 9>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 9>

<item 10>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 10>
=== END ITEM id=bf76884b5ad60417 ===
