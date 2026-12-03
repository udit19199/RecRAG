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

=== ITEM id=0a5bfcc2b5b5794a ===
Gold sentences and facts:
Sentence 0: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail, named for the "Sazerac de Forge et Fils" brand of cognac brandy that served as its original main ingredient. The drink is most traditionally a combination of
  Fact 0.0: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail.
  Fact 0.1: The Sazerac is named for the 'Sazerac de Forge et Fils' brand of cognac brandy.
  Fact 0.2: The 'Sazerac de Forge et Fils' brand of cognac brandy served as the Sazerac's original main ingredient.
  Fact 0.3: The drink is most traditionally a combination of
Sentence 1: The fleur - de-lis is used by a number of sports teams, especially when it echoes a local flag. This is true with the former Quebec Nordiques National Hockey League team and the former Montreal Expos Major League Baseball team, the Serie A team Fiorentina, the Bundesliga side SV Darmstadt 98 (also known as Die Lilien -- The Lilies), the Major League Soccer team the Montreal Impact, the sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League, the Rugby League team Wakefield Trinity Wildcats and the NPSL team Detroit City FC. Marc - André Fleury, a Canadian ice hockey goaltender, has a fleur - de-lis logo on his mask. The UFC Welterweight Champion from 2006 to 2013, Georges St - Pierre, has a tattoo of the fleur - de-lis on his right calf. The IT University of Copenhagen's soccer team ITU F.C. has it in their logo. France used the symbol in the official emblem on the 2019 FIFA Women's World Cup
  Fact 1.0: The fleur-de-lis is used by a number of sports teams, especially when it echoes a local flag.
  Fact 1.1: The former Quebec Nordiques National Hockey League team used the fleur-de-lis.
  Fact 1.2: The former Montreal Expos Major League Baseball team used the fleur-de-lis.
  Fact 1.3: The Serie A team Fiorentina uses the fleur-de-lis.
  Fact 1.4: The Bundesliga side SV Darmstadt 98 (also known as Die Lilien -- The Lilies) uses the fleur-de-lis.
  Fact 1.5: The Major League Soccer team the Montreal Impact uses the fleur-de-lis.
  Fact 1.6: The sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League use the fleur-de-lis.
  Fact 1.7: The Rugby League team Wakefield Trinity Wildcats uses the fleur-de-lis.
  Fact 1.8: The NPSL team Detroit City FC uses the fleur-de-lis.
  Fact 1.9: Marc-André Fleury, a Canadian ice hockey goaltender, has a fleur-de-lis logo on his mask.
  Fact 1.10: Georges St-Pierre was the UFC Welterweight Champion from 2006 to 2013.
  Fact 1.11: Georges St-Pierre has a tattoo of the fleur-de-lis on his right calf.
  Fact 1.12: The IT University of Copenhagen's soccer team ITU F.C. has the fleur-de-lis in their logo.
  Fact 1.13: France used the fleur-de-lis symbol in the official emblem on the 2019 FIFA Women's World Cup.
Sentence 2: McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky. The full name of the brand that appears on the bottle is "McAfee's Benchmark Old No. 8 Brand" (with "Benchmark" rendered in much larger letters than the rest). The primary brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon aged "at least 36 months" according to its label.
  Fact 2.0: McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey.
  Fact 2.1: McAfee's Benchmark is produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky.
  Fact 2.2: The full name of the McAfee's Benchmark brand on the bottle is 'McAfee's Benchmark Old No. 8 Brand'.
  Fact 2.3: 'Benchmark' is rendered in much larger letters than the rest of the name on the bottle.
  Fact 2.4: The primary McAfee's Benchmark brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon.
  Fact 2.5: The primary McAfee's Benchmark brand expression is aged 'at least 36 months' according to its label.

Retrieved items:
<item 1>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 1>

<item 2>
Warsaw
The mermaid (syrenka) is Warsaw's symbol and can be found on statues throughout the city and on the city's coat of arms. This imagery has been in use since at
least the mid-14th century. The oldest existing armed seal of Warsaw is from the year 1390, consisting of a round seal bordered with the Latin inscription
Sigilium Civitatis Varsoviensis (Seal of the city of Warsaw). City records as far back as 1609 document the use of a crude form of a sea monster with a female
upper body and holding a sword in its claws. In 1653 the poet Zygmunt Laukowski asks the question:
</item 2>

<item 3>
Mosaic Dallas
Mosaic Dallas, formerly Fidelity Union Life Insurance Building, is a residential development in the City Center District of downtown Dallas, Texas (USA),
adjacent to Thanks-giving Square. The complex is located at 300 North Akard Street, across the street from DART's Akard Station, which serves its , and light
rail lines.
</item 3>

<item 4>
San Pietro in Ciel d'Oro
San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in
the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick,
with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which
lies before its façade.
</item 4>

<item 5>
Saint Sava
He is widely considered as one of the most important figures of Serbian history. Saint Sava is venerated by the Serbian Orthodox Church as its founder on . Many
artistic works from the Middle Ages to modern times have interpreted his career. He is the patron saint of Serbia, Serbs, and Serbian education. The Church of
Saint Sava in Belgrade is dedicated to him, built where the Ottomans burnt his remains in 1594 during an uprising in which the Serbs used icons of Sava as their
war flags; the church is one of the largest church buildings in the world.
</item 5>

<item 6>
Malchiostro Annunciation
Malchiostro Annunciation is a painting by the Italian Renaissance artist Titian, completed around 1520, and housed in the Cathedral of Treviso, northern Italy.
</item 6>

<item 7>
Dell
Dell service and support brands include the Dell Solution Station (extended domestic support services, previously "Dell on Call"), Dell Support Center (extended
support services abroad), Dell Business Support (a commercial service-contract that provides an industry-certified technician with a lower call-volume than in
normal queues), Dell Everdream Desktop Management ("Software as a Service" remote-desktop management, originally a SaaS company founded by Elon Musk's cousin,
Lyndon Rive, which Dell bought in 2007), and Your Tech Team (a support-queue available to home users who purchased their systems either through Dell's website
or through Dell phone-centers).
</item 7>

<item 8>
Pavonis Mons
Pavonis Mons (Latin for "peacock mountain") is a large shield volcano located in the Tharsis region of the planet Mars. It is the middle member of a chain of
three volcanic mountains (collectively known as the Tharsis Montes) that straddle the Martian equator between longitudes 235°E and 259°E. The volcano was
discovered by the Mariner 9 spacecraft in 1971, and was originally called Middle Spot. Its name formally became Pavonis Mons in 1973. The equatorial location of
its peak and its height make it the ideal terminus for a space elevator, and it has often been proposed as a space elevator location, especially in science
fiction.
</item 8>

<item 9>
Adam Dell
Adam R. Dell (born January 14, 1970) is an American venture capitalist and is the brother of Michael Dell, the founder of computer manufacturing company Dell
Inc.
</item 9>

<item 10>
Super Bowl
Super Bowl The generic Super Bowl logo used since Super Bowl XLV in 2011, showcasing the Vince Lombardi Trophy. First played January 15, 1967; 51 years ago
(1967 - 01 - 15) Trophy Vince Lombardi Trophy Recent and upcoming games 2017 season Super Bowl LII U.S. Bank Stadium (February 4, 2018) 2018 season Super Bowl
LIII Mercedes - Benz Stadium (February 3, 2019)
</item 10>

<item 11>
Cork (city)
Cork features architecturally notable buildings originating from the Medieval to Modern periods. The only notable remnant of the Medieval era is the Red Abbey.
There are two cathedrals in the city; St. Mary's Cathedral and Saint Fin Barre's Cathedral. St Mary's Cathedral, often referred to as the North Cathedral, is
the Catholic cathedral of the city and was begun in 1808. Its distinctive tower was added in the 1860s. St Fin Barre's Cathedral serves the Protestant faith and
is possibly the more famous of the two. It is built on the foundations of an earlier cathedral. Work began in 1862 and ended in 1879 under the direction of
architect William Burges.
</item 11>

<item 12>
Malden Catholic High School
Malden Catholic High School is a private, Catholic secondary school located in Malden, Massachusetts. The school was founded by the Congregation of the Brothers
of St. Francis Xavier, an international congregation of religious brothers. It is a member of the Xaverian Brothers Sponsored Schools and the National Catholic
Educational Association.
</item 12>

<item 13>
Gender symbol
The two standard sex symbols are the Mars symbol ♂ (often considered to represent a shield and spear) for male and Venus symbol ♀ (often considered to represent
a bronze mirror with a handle) for female, derived from astrological symbols, denoting the classical planets Mars and Venus, respectively. They were first used
to denote the effective sex of plants (i.e. sex of individual in a given crossbreed, since most plants are hermaphroditic) by Carl Linnaeus in 1751.
</item 13>

<item 14>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 14>

<item 15>
Mount McCallum
Mount McCallum () is a peak rising to about immediately northwest of the Mount Marwick, in the Explorers Range of the Bowers Mountains in Antarctica. Following
a proposal by M.G. Laird, leader of a New Zealand Antarctic Research Programme geological party to the area, 1981–82, the mountain was named after New Zealand
scientist and mountaineer G. McCallum, who worked in Antarctica in the 1963–64 season, and who perished in an avalanche on Mount Ruapehu, New Zealand, in 1981.
</item 15>

<item 16>
A (Pretty Little Liars)
After the revelation of Mona Vanderwaal as the first and original ``A '', she began receiving visits from someone, known as Red Coat, who offered her a
partnership and together they built up the`` A-Team''. The team had many members but disbanded after the season three finale and Big A began working with a
single ally. The identity of the second ``A '', Red Coat, and the leader of the`` A-Team'' was revealed to be CeCe Drake, while her ally that donned the Black
Widow and other Red Coat disguise was revealed to be Sara Harvey. Five years later, a new mysterious entity arises and begins using Emojis to communicate but
later baptizes themselves as ``A.D. '', while the Liars refer to the anonymous figure as Uber A. Then, in the Series Finale,`` A.D.'' reveals themselves to be
Alex Drake, the twin sister of Spencer.
</item 16>

<item 17>
Madonna (entertainer)
Madonna's Italian-Catholic background and her relationship with her parents are reflected in the album Like a Prayer. It was an evocation of the impact religion
had on her career. Her video for the title track contains Catholic symbolism, such as the stigmata. During The Virgin Tour, she wore a rosary and prayed with it
in the music video for "La Isla Bonita". The "Open Your Heart" video sees her boss scolding her in the Italian language. On the Who's That Girl World Tour, she
dedicated the song "Papa Don't Preach" to Pope John Paul II.
</item 17>

<item 18>
Tucson, Arizona
On Sentinel Peak (also known as "'A' Mountain"), just west of downtown, there is a giant "A" in honor of the University of Arizona. Starting in about 1916, a
yearly tradition developed for freshmen to whitewash the "A", which was visible for miles. However, at the beginning of the Iraq War, anti-war activists painted
it black. This was followed by a paint scuffle where the "A" was painted various colors until the city council intervened. It is now red, white and blue except
when it is white or another color decided by a biennial election. Because of the three-color paint scheme often used, the shape of the A can be vague and
indistinguishable from the rest of the peak. The top of Sentinel Peak, which is accessible by road, offers an outstanding scenic view of the city looking
eastward. A parking lot located near the summit of Sentinel Peak was formerly a popular place to watch sunsets or view the city lights at night.
</item 18>

<item 19>
Innsbruck Cathedral
Innsbruck Cathedral, also known as the Cathedral of St. James (), is an eighteenth-century Baroque cathedral of the Roman Catholic Diocese of Innsbruck in the
city of Innsbruck, Austria, dedicated to the apostle Saint James, son of Zebedee. Based on designs by the architect Johann Jakob Herkomer, the cathedral was
built between 1717 and 1724 on the site of a twelfth-century Romanesque church. The interior is enclosed by three domed vaults spanning the nave, and a dome
with lantern above the chancel. With its lavish Baroque interior, executed in part by the Asam brothers, St. James is considered among the most important
Baroque buildings in the Tyrol.
</item 19>

<item 20>
ISO 3166-2:DM
ISO 3166-2:DM is the entry for Dominica in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 20>

<item 21>
Miami (Damien Saez album)
Miami also known as Miami - Holy Bible is a 2013 album by French singer-songwriter Damien Saez being his 8th studio album. It is credited on the album cover as
Saez. The album was recorded in Davout Studios and released on Wagram Records.
</item 21>

<item 22>
New Orleans Saints
The New Orleans Saints are a professional American football team based in New Orleans, Louisiana. The Saints currently compete in the National Football League
(NFL) as a member of the league's National Football Conference (NFC) South division. The team was founded by John W. Mecom Jr., David Dixon and the city of New
Orleans. The Saints began play in Tulane Stadium in 1967.
</item 22>

<item 23>
University of Notre Dame
It also operates facilities in Chicago and Cincinnati for its executive MBA program. Additionally, the Alliance for Catholic Education program offers a Master
of Education program where students study at the university during the summer and teach in Catholic elementary schools, middle schools, and high schools across
the Southern United States for two school years.
</item 23>

<item 24>
Gillette Stadium
Gillette Stadium is a stadium located in Foxborough, Massachusetts, 28 miles (45 km) southwest of downtown Boston and 20 miles (32 km) northeast of downtown
Providence, Rhode Island. It serves as the home stadium and administrative offices for both the NFL's New England Patriots football franchise and MLS's New
England Revolution soccer team. In 2012, it also became the home stadium for the football program of the University of Massachusetts (UMass), while on - campus
Warren McGuirk Alumni Stadium was undergoing renovations. Gillette will continue to host higher attended home games.
</item 24>

<item 25>
Fleur-de-lis
The fleur - de-lis is used by a number of sports teams, especially when it echoes a local flag. This is true with the former Quebec Nordiques National Hockey
League team and the former Montreal Expos Major League Baseball team, the Serie A team Fiorentina, the Bundesliga side SV Darmstadt 98 (also known as Die Lilien
-- The Lilies), the Major League Soccer team the Montreal Impact, the sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League, the
Rugby League team Wakefield Trinity Wildcats and the NPSL team Detroit City FC. Marc - André Fleury, a Canadian ice hockey goaltender, has a fleur - de-lis logo
on his mask. The UFC Welterweight Champion from 2006 to 2013, Georges St - Pierre, has a tattoo of the fleur - de-lis on his right calf. The IT University of
Copenhagen's soccer team ITU F.C. has it in their logo. France used the symbol in the official emblem on the 2019 FIFA Women's World Cup
</item 25>

<item 26>
Cardinal (Catholic Church)
It is because of the scarlet color of cardinals' vesture that the bird of the same name has become known as such.[citation needed]
</item 26>

<item 27>
3M
The 3M Company, formerly known as the Minnesota Mining and Manufacturing Company is an American multinational conglomerate corporation operating in the fields
of industry, worker safety, health care, and consumer goods. The company produces a variety of products, including adhesives, abrasives, laminates, passive fire
protection, personal protective equipment, window films, paint protection films, dental and orthodontic products, electrical & electronic connecting and
insulating materials, medical products, car-care products, electronic circuits, healthcare software and optical films. It is based in Maplewood, Minnesota, a
suburb of St. Paul.
</item 27>

<item 28>
Capital Bars
Capital Bars plc (formerly known as Break for the Border Group plc) is an Irish leisure company based in Dublin. Its core business is the acquisition,
development and operation of bars, hotels and restaurants, all based in Dublin city centre. Brothers Desmond and Liam O'Dwyer control the company as Joint
Managing Directors. After acquiring Capital Bars in 2001, the O’Dwyers took the company private the following year.
</item 28>

<item 29>
Mount Macelwane
Mount Macelwane () is the highest peak in the eastern part of the Nash Hills of Antarctica. The peak was positioned by the U.S. Ellsworth–Byrd Traverse Party on
December 14, 1958, and named for Reverend James B. Macelwane, S.J., first chairman of the Technical Panel for Seismology and Gravity of the U.S. National
Committee for the International Geophysical Year, as set up by the National Academy of Sciences. It lies within the Chilean Antarctic Territory.
</item 29>

<item 30>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 30>

<item 31>
Cardinal (Catholic Church)
When in choir dress, a Latin-rite cardinal wears scarlet garments — the blood-like red symbolizes a cardinal's willingness to die for his faith. Excluding the
rochet — which is always white — the scarlet garments include the cassock, mozzetta, and biretta (over the usual scarlet zucchetto). The biretta of a cardinal
is distinctive not merely for its scarlet color, but also for the fact that it does not have a pompon or tassel on the top as do the birettas of other prelates.
Until the 1460s, it was customary for cardinals to wear a violet or blue cape unless granted the privilege of wearing red when acting on papal business. His
normal-wear cassock is black but has scarlet piping and a scarlet fascia (sash). Occasionally, a cardinal wears a scarlet ferraiolo which is a cape worn over
the shoulders, tied at the neck in a bow by narrow strips of cloth in the front, without any 'trim' or piping on it.
</item 31>

<item 32>
Paris
Montmartre gained its name from the martyrdom of Saint Denis, first bishop of Paris, atop the Mons Martyrum, "Martyr's mound", in 250.
</item 32>

<item 33>
Sant'Eustachio
Sant'Eustachio is a Roman Catholic titular church and minor basilica in Rome, named for the martyr Saint Eustace. It is located on Via di Sant'Eustachio in the
rione Sant'Eustachio, a block west of the Pantheon and via della Rotonda, and a block east of Sant'Ivo alla Sapienza and the Via della Dogana Vecchia.
</item 33>

<item 34>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 34>

<item 35>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 35>

<item 36>
Small Cowper Madonna
In 2015 the National Gallery of Art loaned the "Small Cowper Madonna" to the Worcester Art Museum in Massachusetts (U.S.) to be exhibited alongside "The Virgin
and Child (The Northbrook Madonna)". The Northbrook Madonna is in the Worcester Art Museum's permanent collection and was once attributed to Raphael. One hope
of the exhibition was to identify the Master of the Northbrook Madonna.
</item 36>

<item 37>
Miller Brewing Company
The Miller Brewing Company is an American beer brewing company headquartered in Milwaukee, Wisconsin. The company has brewing facilities in Albany, Georgia;
Chippewa Falls, Wisconsin; Fort Worth, Texas; Irwindale, California; Milwaukee, Wisconsin; and Trenton, Ohio. On July 1, 2008, SABMiller formed MillerCoors, a
joint venture with rival Molson Coors to consolidate the production and distribution of its products in the United States, with each parent company's corporate
operations and international operations to remain separate and independent of the joint venture.
</item 37>

<item 38>
Benny Beaver
Benny Beaver is the official mascot of Oregon State University and winner of the 2011 Capital One Mascot of the Year write - in campaign. The exact date of when
the name was first used as the university's mascot is not known, but photographs in the school's yearbook document its use as early as the 1940s.
</item 38>

<item 39>
Blanton's
Blanton's is a brand of bourbon whiskey produced and marketed by the Sazerac Company. It is distilled in Frankfort, Kentucky at the Buffalo Trace Distillery.
</item 39>

<item 40>
Annunciation with St. Margaret and St. Ansanus
The Annunciation with St. Margaret and St. Ansanus is a painting by the Italian Gothic artists Simone Martini and Lippo Memmi, now housed in the Uffizi Gallery
in Florence, Italy. It is a wooden triptych painted in tempera and gold, with a central panel having double size. Considered Martini's masterwork and one of the
most outstanding works of Gothic painting, the work was originally painted for a side altar in the Siena Cathedral.
</item 40>

<item 41>
The Martyrdom of Saint Lawrence (Titian)
The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned
a second version in 1567 for the basilica at El Escorial.
</item 41>

<item 42>
ISO 3166-2:BE
ISO 3166-2:BE is the entry for Belgium in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g. provinces or states) of all countries coded in ISO 3166-1.
</item 42>

<item 43>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 43>

<item 44>
Made in USA
The Made in USA mark is a country of origin label indicating the product is ``all or virtually all ''made in the United States. The label is regulated by the
Federal Trade Commission (FTC).
</item 44>

<item 45>
Basilica del Santo Niño
The Basílica Minore del Santo Niño de Cebú (Minor Basilica of the Holy Child of Cebú) commonly known as the Santo Niño Basilica, is a minor basilica in Cebu
City in the Philippines that was founded in the 1565 by Fray Andrés de Urdaneta, O.S.A. and Fray Diego de Herrera, O.S.A.. The oldest Roman Catholic church in
the country, it is built on the spot where the image of the Santo Niño de Cebú was found during the expedition of Miguel López de Legazpi. The icon, a statuette
of the Child Jesus, is the same one presented by Ferdinand Magellan to the chief consort of Rajah Humabon upon the royal couple's christening on April 14, 1521.
It was found by a soldier named Juan de Camuz forty years later, preserved in a wooden box, after Legazpi had razed a local village. When Pope Paul VI made the
church a basilica in 1965, he declared it to be "the symbol of the birth and growth of Christianity in the Philippines."
</item 45>

<item 46>
McCauley Mountain (Pennsylvania)
McCauley Mountain (also known as McAuley Mountain or McCauley's Mountain) is a mountain in Columbia County, Pennsylvania, in the United States. Its official
elevation is above sea level. The mountain is a synclinal mountain. Main rock formations on and near it include the Mauch Chunk Formation and the Pottsville
Formation. There are also coal deposits on it. The coal deposits were discovered in 1826 and mining of them began in the 1850s. However, coal mining on the east
side of the mountain proved to be a commercial failure. There are a number of ponds on the mountain, some of which were created during the mining. However,
others are natural vernal pools. Some of the ponds are surrounded by hemlocks and deciduous trees. Major streams near the mountain include Scotch Run, Beaver
Run, and Catawissa Creek. The mountain is named after Alexander McCauley, who settled there in 1774.
</item 46>

<item 47>
Mildburh
Mildburh was a daughter of Merewalh, King of the Mercian sub-kingdom of Magonsaete, and Domne Eafe. She was the older sister of Saint Mildrith and Saint
Mildgytha. The three sisters have been likened to the three theological virtues: Milburh to faith, Mildgytha to hope, and Mildrith to charity.
</item 47>

<item 48>
Kauffmann Memorial
Kauffmann Memorial is a public artwork by American artist William Ordway Partridge, located at Rock Creek Cemetery in Washington, D.C., United States. Kauffmann
Memorial was originally surveyed as part of the Smithsonian's Save Outdoor Sculpture! survey in 1993. The memorial is a tribute and grave for the former owner
of the "Washington Star", Samuel Kauffmann.
</item 48>

<item 49>
Mosaic
In the small shrine of San Vittore in ciel d'oro, now a chapel of Sant'Ambrogio, every surface is covered with mosaics from the second half of the 5th century.
Saint Victor is depicted in the center of the golden dome, while figures of saints are shown on the walls before a blue background. The low spandrels give space
for the symbols of the four Evangelists.
</item 49>

<item 50>
Alma mater
Before its current usage, alma mater was an honorific title for various Latin mother goddesses, especially Ceres or Cybele, and later in Catholicism for the
Virgin Mary. It entered academic usage when the University of Bologna adopted the motto Alma Mater Studiorum ("nurturing mother of studies"), which describes
its heritage as the oldest operating university in the Western world. It is related to alumnus, a term used for a university graduate that literally means a
"nursling" or "one who is nourished".
</item 50>

<item 51>
Billiken
Today, the Billiken is the official mascot of Saint Louis University and St. Louis University High School, both Jesuit institutions located in St. Louis. The
Billiken is also the official mascot of the Royal Order of Jesters, an invitation only Shriner group, affiliated with Freemasonry. The Billiken also became the
namesake of Billiken Shokai, the Japanese toy & model manufacturing company (established 1976).
</item 51>

<item 52>
ASME Medal
The ASME Medal, created in 1920, is the highest award bestowed by the ASME (founded as the American Society of Mechanical Engineers) Board of Governors for
"eminently distinguished engineering achievement". The award has been presented every year since 1996 (first medalist was awarded in 1921), and it consists of a
$15,000 honorarium, a certificate, a travel supplement not to exceed $750, and a gold medal inscribed with the words, "What is not yet, may be".
</item 52>

<item 53>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 53>

<item 54>
Michael P. McAuliffe
Michael P. McAuliffe (born December 7, 1963) is a former Republican member of the Illinois House of Representatives, representing the 20th district in
northwestern Chicago. He was first appointed in 1997, following the death of his father, Roger McAuliffe; between them, the McAuliffes represented northwestern
Chicago for 46 years. On June 17, 2019, McAuliffe resigned from the Illinois House of Representatives. He was the only Republican to represent a significant
portion of Chicago in the Illinois General Assembly. On June 29, 2019, Republican Bradley Stephens, the Mayor of Rosemont, was appointed to succeed McAuliffe.
</item 54>

<item 55>
Mechtilde of the Blessed Sacrament
Mechtilde of the Blessed Sacrament (birth name Catherine de Bar, 31 December 1614 – 6 April 1698), was born at Saint-Dié, Lorraine in northeastern France.
</item 55>

<item 56>
McLean Glacier
McLean Glacier () is a tributary glacier located north of Mount Hemphill in the southwest part of the Anare Mountains, Antarctica, draining west and entering
the lower part of Ebbe Glacier just south of Beaman Glacier. It was named by the Advisory Committee on Antarctic Names for Kenneth S. McLean, a topographic
engineer with the United States Geological Survey Topo East–West party that surveyed this area in the 1962–63 season.
</item 56>

<item 57>
Statue of Pope Clement X
The Statue of Pope Clement X is one of the final sculptural works executed by the Italian artist Gian Lorenzo Bernini. It depicts Pope Clement X in the act of
benediction, and is housed in the Galleria Nazionale d'Arte Antica in the Palazzo Barberini, Rome.
</item 57>

<item 58>
A-135 anti-ballistic missile system
The A-135 (NATO: ABM-3 Gorgon) anti-ballistic missile system is a Russian military complex deployed around Moscow to counter enemy missiles targeting the city
or its surrounding areas. It is a successor to the previous A-35, and complies with the 1972 Anti-Ballistic Missile Treaty.
</item 58>

<item 59>
Dell
Dell previously had its headquarters in the Arboretum complex in northern Austin, Texas. In 1989 Dell occupied 127,000 square feet (11,800 m2) in the Arboretum
complex. In 1990, Dell had 1,200 employees in its headquarters. In 1993, Dell submitted a document to Round Rock officials, titled "Dell Computer Corporate
Headquarters, Round Rock, Texas, May 1993 Schematic Design." Despite the filing, during that year the company said that it was not going to move its
headquarters. In 1994, Dell announced that it was moving most of its employees out of the Arboretum, but that it was going to continue to occupy the top floor
of the Arboretum and that the company's official headquarters address would continue to be the Arboretum. The top floor continued to hold Dell's board room,
demonstration center, and visitor meeting room. Less than one month prior to August 29, 1994, Dell moved 1,100 customer support and telephone sales employees to
Round Rock. Dell's lease in the Arboretum had been scheduled to expire in 1994.
</item 59>

<item 60>
Red
Surveys show that red is the color most associated with courage. In western countries red is a symbol of martyrs and sacrifice, particularly because of its
association with blood. Beginning in the Middle Ages, the Pope and Cardinals of the Roman Catholic Church wore red to symbolize the blood of Christ and the
Christian martyrs. The banner of the Christian soldiers in the First Crusade was a red cross on a white field, the St. George's Cross. According to Christian
tradition, Saint George was a Roman soldier who was a member of the guards of the Emperor Diocletian, who refused to renounce his Christian faith and was
martyred. The Saint George's Cross became the Flag of England in the 16th century, and now is part of the Union Flag of the United Kingdom, as well as the Flag
of the Republic of Georgia.
</item 60>

<item 61>
Standard Insurance Company
Standard Insurance Company, also branded as The Standard, is an American insurance and financial company which is a subsidiary of StanCorp Financial Group,
headquartered in Portland, Oregon. On July 23, 2015, Meiji Yasuda, a Japanese mutual insurance group, made an offer to purchase Stancorp Financial for $5
billion. The transaction was completed in the first quarter of 2016.
</item 61>

<item 62>
Saburro Peak
Saburro Peak is a peak in Antarctica to the south of Doll Peak in the south part of Ravens Mountains, Britannia Range. Named after Colonel Richard M.Saburro,
Commander, Operation DEEP FREEZE who was assigned to this position from the 109 AG of the New York Air National Guard. Saburro was the first US Air Force
Commander of Operation DEEP FREEZE following 45 years of command by the US Navy. The Operation provides military logistics support to the National Science
Foundation's US Antarctic Program.
</item 62>

<item 63>
Martin Marietta
The Martin Marietta Corporation was an American company founded in 1961 through the merger of Glenn L. Martin Company and American Marietta Corporation. The
combined company became a leader in chemicals, aerospace, and electronics. In 1995, it merged with Lockheed Corporation to form Lockheed Martin.
</item 63>

<item 64>
Santa Monica, California
Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the
area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two
different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast
day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were
reminiscent of the tears that Saint Monica shed over her son's early impiety.
</item 64>

<item 65>
Mosaic
In the following century Ravenna, the capital of the Western Roman Empire, became the center of late Roman mosaic art (see details in Ravenna section). Milan
also served as the capital of the western empire in the 4th century. In the St Aquilinus Chapel of the Basilica of San Lorenzo, mosaics executed in the late 4th
and early 5th centuries depict Christ with the Apostles and the Abduction of Elijah; these mosaics are outstanding for their bright colors, naturalism and
adherence to the classical canons of order and proportion. The surviving apse mosaic of the Basilica of Sant'Ambrogio, which shows Christ enthroned between
Saint Gervasius and Saint Protasius and angels before a golden background date back to the 5th and to the 8th century, although it was restored many times
later. The baptistery of the basilica, which was demolished in the 15th century, had a vault covered with gold-leaf tesserae, large quantities of which were
found when the site was excavated.
</item 65>

<item 66>
Albi Cathedral
The Cathedral Basilica of Saint Cecilia (French: "Basilique Cathédrale Sainte-Cécile d'Albi"), also known as Albi Cathedral, is the most important Catholic
building in Albi, France and is the seat of the Catholic Archbishop of Albi. First built as a fortress in the aftermath of the Albigensian Crusade; begun in
1282 and under construction for 200 years, it is claimed to be the largest brick building in the world.
</item 66>

<item 67>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 67>

<item 68>
Martyrs' Shrine
The Martyrs' Shrine is a Roman Catholic church in Midland, Ontario, Canada, which is consecrated to the memory of the Canadian Martyrs, six Jesuit Martyrs and
two lay persons from the mission of Sainte-Marie among the Hurons. It is one of nine national shrines in Canada, including, among others, St. Joseph's Oratory
in Montreal and the Basilica of Sainte-Anne-de-Beaupré.
</item 68>

<item 69>
University of Miami
University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years
ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost
Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S.
Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis
Website www.miami.edu
</item 69>

<item 70>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 70>

<item 71>
Market Square (High Point, North Carolina)
Market Square is a furniture showroom complex in High Point, North Carolina, owned by International Market Centers which is the largest building in North
Carolina on the National Register of Historic Places (NRHP), and the sixth largest in the United States. Known also as Tomlinson Chair Manufacturing Company
Complex, it was listed on the NRHP under that name. The former manufacturing complex includes the oldest factory building in the city, and its renovation has
been credited with making High Point a successful furniture exhibition center. A 16-story addition in 1990 is one of the city's tallest buildings.
</item 71>

<item 72>
Moitaka
Moitaka is a suburb of Port Moresby, the capital city of Papua New Guinea. It contains the Moitaka Wildlife Sanctuary.
</item 72>

<item 73>
Charleston, South Carolina
During this period, the Weapons Station was the Atlantic Fleet's loadout base for all nuclear ballistic missile submarines. Two SSBN "Boomer" squadrons and a
submarine tender were homeported at the Weapons Station, while one SSN attack squadron, Submarine Squadron 4, and a submarine tender were homeported at the
Naval Base. At the 1996 closure of the station's Polaris Missile Facility Atlantic (POMFLANT), over 2,500 nuclear warheads and their UGM-27 Polaris, UGM-73
Poseidon, and UGM-96 Trident I delivery missiles (SLBM) were stored and maintained, guarded by a U.S. Marine Corps security force company.
</item 73>

<item 74>
Cork (city)
Cork City is at the heart of industry in the south of Ireland. Its main area of industry is pharmaceuticals, with Pfizer Inc. and Swiss company Novartis being
big employers in the region. The most famous product of the Cork pharmaceutical industry is Viagra. Cork is also the European headquarters of Apple Inc. where
over 3,000 staff are involved in manufacturing, R&D and customer support. Logitech and EMC Corporation are also important IT employers in the area. Three
hospitals are also among the top ten employers in the city (see table below).
</item 74>

<item 75>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 75>

<item 76>
Delta DMD
Delta DMD (), a subsidiary company of Delta Holding, is an importer and wholesaler of food and beauty products with headquarters in Belgrade, Serbia. It is also
operating in neighboring Montenegro. It was founded in 1997, and has around 340 employees.
</item 76>

<item 77>
Dedication of Saints Peter and Paul
The Dedication of the Basilicas of the Apostles Peter and Paul is a feast day on the liturgical calendar of the Catholic Church, which is celebrated on 18
November.
</item 77>

<item 78>
Sazerac
The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail, named for the "Sazerac de Forge et Fils" brand of cognac brandy that served as its
original main ingredient. The drink is most traditionally a combination of
</item 78>

<item 79>
Chris Klaus
Christopher W. Klaus (born 1973 in Sarasota, Florida) is an American technology entrepreneur. He was founder and CTO of Internet Security Systems (ISS), a
company which he started in the early 1990s, and then sold to IBM in 2006 for $1.3B. As of 2016, he is the CEO of Kaneva, a game company which he founded in
2004, and also the main financier for multiple business accelerators in the Atlanta area.
</item 79>

<item 80>
McAfee
On January 4, 2006, the Securities and Exchange Commission filed suit against McAfee for overstating its 1998–2000 net revenue by US$622,000,000. Without
admitting any wrongdoing, McAfee simultaneously settled the complaint, and agreed to pay a $50 million penalty and rework its accounting practices. The fine was
for accounting fraud; known as channel stuffing that served to inflate their revenue to their investors.
</item 80>

<item 81>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 81>

<item 82>
McCormack, Minnesota
McCormack is an unorganized territory in Saint Louis County, Minnesota, United States; located near Hibbing and Balkan Township. The population was 237 at the
2000 census.
</item 82>

<item 83>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 83>

<item 84>
Roman Catholic Archdiocese of Brisbane
Archdiocese of Brisbane Archidioecesis Brisbanensis Coat of Arms of the Archdiocese of Brisbane Location Country Australia Territory South East region of
Queensland, including Greater Brisbane Ecclesiastical province Brisbane 27 ° 27 ′ 56 ''S 153 ° 02 ′ 41'' E ﻿ / ﻿ 27.46556 ° S 153.04472 ° E ﻿ / - 27.46556;
153.04472 Statistics Area 65,000 km (25,000 sq mi) Population - Total - Catholics (as of 2012) 2,849,000 663,000 (23.3%) Parishes 103 Information Denomination
Catholic Church Sui iuris church Latin Church Rite Roman Rite Established 12 April 1859 as the Diocese of Brisbane; 10 May 1887 as the Archdiocese of Brisbane
Cathedral Cathedral of St Stephen Patron saint Saint Mary of the Cross Secular priests 245 Current leadership Pope Francis Archbishop of Brisbane Mark Coleridge
Auxiliary Bishops Joseph John Oudeman, O.F.M. Cap. Emeritus Bishops John Bathersby Website www.bne.catholic.net.au
</item 84>

<item 85>
Anthony of Padua
Saint Anthony of Padua (Portuguese: Santo António de Lisboa), born Fernando Martins de Bulhões (15 August 1195 -- 13 June 1231), also known as Anthony of
Lisbon, was a Portuguese Catholic priest and friar of the Franciscan Order. He was born and raised by a wealthy family in Lisbon, Portugal, and died in Padua,
Italy. Noted by his contemporaries for his powerful preaching, expert knowledge of scripture, and undying love and devotion to the poor and the sick, he was one
of the most quickly canonized saints in church history. He was proclaimed a Doctor of the Church on 16 January 1946. He is also the patron saint of lost things.
</item 85>

<item 86>
Richard Stallman
In 1985, Stallman published the GNU Manifesto, which outlined his motivation for creating a free operating system called GNU, which would be compatible with
Unix. The name GNU is a recursive acronym for "GNU's Not Unix". Soon after, he started a nonprofit corporation called the Free Software Foundation to employ
free software programmers and provide a legal infrastructure for the free software movement. Stallman is the nonsalaried president of the FSF, which is a
501(c)(3) nonprofit organization founded in Massachusetts. Stallman popularized the concept of copyleft, a legal mechanism to protect the modification and
redistribution rights for free software. It was first implemented in the GNU Emacs General Public License, and in 1989 the first program-independent GNU General
Public License (GPL) was released. By then, much of the GNU system had been completed.
</item 86>

<item 87>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 87>

<item 88>
Holy Name Cathedral (Steubenville, Ohio)
Holy Name Cathedral is a Catholic cathedral in Steubenville, Ohio, United States. It is the seat of the Diocese of Steubenville.
</item 88>

<item 89>
Pub
Many names for pubs that appear nonsensical may have come from corruptions of old slogans or phrases, such as "The Bag o'Nails" (Bacchanals), "The Goat and
Compasses" (God Encompasseth Us), "The Cat and the Fiddle" (Chaton Fidèle: Faithful Kitten) and "The Bull and Bush", which purportedly celebrates the victory of
Henry VIII at "Boulogne Bouche" or Boulogne-sur-Mer Harbour.
</item 89>

<item 90>
Mantell Screes
The Mantell Screes () are a rock spur rising to about and bounded by screes (taluses), located northwest of Arkell Cirque on the north side of the Read
Mountains, Shackleton Range, Antarctica. The feature was photographed from the air by the U.S. Navy, 1967, and surveyed by the British Antarctic Survey,
1968–71. In association with the names of geologists grouped in this area, it was named by the UK Antarctic Place-Names Committee in 1971 after English surgeon
and geologist Gideon A. Mantell, known for his discovery of the iguanodon and three other fossil reptiles.
</item 90>

<item 91>
Kapsch
The Kapsch Group, headquartered in Vienna, Austria, is an international Road Telematics, Information Technology and Telecommunications Company. The corporate
group, with more than 5,000 employees worldwide generated total revenue of € 908.8 million as of March 2015.
</item 91>

<item 92>
Abraham & Straus
BULLET::::- 1900's - Federated Department Stores, Inc. was formed in 1900 as a holding company by several family-owned department stores, including Abraham &
Straus, F&R Lazarus & Co. (along with its Cincinnati-based subsidiary, Shillito's), and Filene's of Boston. Corporate offices established in Columbus, Ohio,
later moved to Cincinnati. In 1992, Federated Department Stores merges with Allied Stores Corporation. The A&S and Jordan Marsh divisions were consolidated,
forming the A&S/Jordan Marsh division, headquartered in Brooklyn, NY. Early in the new year, Macy's files for bankruptcy protection under Chapter 11. In 1994
the Federated Department Stores acquired the now bankrupt R.H. Macy & Company and combines Macy's, headquartered in New York City, with A&S/Jordan Marsh. In
1995, the name Abraham & Straus is dropped in favor of the more widely known name Macy's, and Macy's East is formed. Other A&S locations were converted to
Stern's.
</item 92>

<item 93>
The Man from U.N.C.L.E.
Originally, co-creator Sam Rolfe wanted to leave the meaning of U.N.C.L.E. ambiguous so it could refer to either ``Uncle Sam ''or the United Nations. Concerns
by Metro - Goldwyn - Mayer's (MGM) legal department about using`` U.N.'' for commercial purposes resulted in the producers' clarification that U.N.C.L.E. was an
acronym for the United Network Command for Law and Enforcement. Each episode had an ``acknowledgement ''to the U.N.C.L.E. in the end titles.
</item 93>

<item 94>
McAfee's Benchmark
McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky. The
full name of the brand that appears on the bottle is "McAfee's Benchmark Old No. 8 Brand" (with "Benchmark" rendered in much larger letters than the rest). The
primary brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon aged "at least 36 months" according to its label.
</item 94>

<item 95>
Mission San Carlos Borromeo de Carmelo
Mission San Carlos Borromeo de Carmelo The façade of the capilla (chapel) at Mission San Carlos Borromeo de Carmelo. Location in the Monterey Peninsula Location
3080 Rio Rd. Carmel - by - the - Sea, California, 93923 Coordinates 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861
Coordinates: 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861 Name as founded La Misión San Carlos Borromeo del Río
Carmelo English translation The Mission of Saint Charles Borromeo of the Carmel River Patron Saint Charles Borromeo Nickname (s) ``Father of the Alta California
Missions ''Founding date June 3,
</item 95>

<item 96>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 96>

<item 97>
GAM-63 RASCAL
The GAM-63 RASCAL was a supersonic air-to-surface missile that was developed by the Bell Aircraft Company. The RASCAL was the United States Air Force's first
nuclear armed standoff missile. The RASCAL was initially designated the ASM-A-2, then re-designated the B-63 in 1951 and finally re-designated the GAM-63 in
1955. The name RASCAL was the acronym for RAdar SCAnning Link, the missile's guidance system. The RASCAL project was cancelled in September 1958.
</item 97>

<item 98>
Milan, New Orleans
Milan is a neighborhood of the city of New Orleans, Louisiana, U.S.A. A sub-district of the Central City/Garden District Area, its boundaries as defined by the
City Planning Commission are: South Claiborne Avenue to the north, Toledano Street and Louisiana Avenue to the east, St. Charles Avenue to the south, and
Napoleon Avenue to the west.
</item 98>

<item 99>
Bakke Mountain
Bakke Mountain is a summit located in the town of Florida, Massachusetts. It was named for Master Sergeant Roald Bakke, who died in the collapse of Texas Tower
4. The mountain is the scene of wildlife and forest conservation efforts and serves as one of the primary sites of the Hoosac Wind Project. The Bakke Mountain
Wind Farm is a proposed alternative energy wind plant located on the mountain.
</item 99>

<item 100>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 100>
=== END ITEM id=0a5bfcc2b5b5794a ===

=== ITEM id=86388b67f3086a52 ===
Gold sentences and facts:
Sentence 0: Year Player Sacks Team 1982 Doug Martin * 11.5 Minnesota Vikings Mark Gastineau * 19.0 New York Jets 1984 Mark Gastineau * 22.0 New York Jets 1985 Richard Dent 17.0 Chicago Bears 1986 Lawrence Taylor 20.5 New York Giants Reggie White 21.0 Philadelphia Eagles Reggie White 18.0 Philadelphia Eagles Chris Doleman 21.0 Minnesota Vikings Derrick Thomas 20.0 Kansas City Chiefs 1991 Pat Swilling 17.0 New Orleans Saints Clyde Simmons 19.0 Philadelphia Eagles Neil Smith 15.0 Kansas City Chiefs Kevin Greene 14.0 Pittsburgh Steelers 1995 Bryce Paup 17.5 Buffalo Bills Kevin Greene 14.5 Carolina Panthers John Randle 15.5 Minnesota Vikings 1998 Michael Sinclair 16.5 Seattle Seahawks 1999 Kevin Carter 17.0 St. Louis Rams 2000 La'Roi Glover 17.0 New Orleans Saints Michael Strahan 22.5 New York Giants 2002 Jason Taylor 18.5 Miami Dolphins 2003 Michael Strahan 18.5 New York Giants Dwight Freeney 16.0 Indianapolis Colts 2005 Derrick Burgess 16.0 Oakland Raiders 2006 Shawne Merriman 17.0 San Diego Chargers 2007 Jared Allen 15.5 Kansas City Chiefs 2008 DeMarcus Ware 20.0 Dallas Cowboys 2009 Elvis Dumervil 17.0 Denver Broncos DeMarcus Ware 15.5 Dallas Cowboys 2011 Jared Allen 22.0 Minnesota Vikings 2012 J.J. Watt 20.5 Houston Texans 2013 Robert Mathis 19.5 Indianapolis Colts 2014 Justin Houston 22.0 Kansas City Chiefs 2015 J.J. Watt 17.5 Houston Texans 2016 Vic Beasley 15.5 Atlanta Falcons 2017 Chandler Jones 17.0 Arizona Cardinals
  Fact 0.0: In 1982, Doug Martin, marked with an asterisk, recorded 11.5 sacks for the Minnesota Vikings.
  Fact 0.1: In 1982, Mark Gastineau, marked with an asterisk, recorded 19.0 sacks for the New York Jets.
  Fact 0.2: In 1984, Mark Gastineau, marked with an asterisk, recorded 22.0 sacks for the New York Jets.
  Fact 0.3: In 1985, Richard Dent recorded 17.0 sacks for the Chicago Bears.
  Fact 0.4: In 1986, Lawrence Taylor recorded 20.5 sacks for the New York Giants.
  Fact 0.5: In 1986, Reggie White recorded 21.0 sacks for the Philadelphia Eagles.
  Fact 0.6: In 1986, Reggie White recorded 18.0 sacks for the Philadelphia Eagles.
  Fact 0.7: In 1986, Chris Doleman recorded 21.0 sacks for the Minnesota Vikings.
  Fact 0.8: In 1986, Derrick Thomas recorded 20.0 sacks for the Kansas City Chiefs.
  Fact 0.9: In 1991, Pat Swilling recorded 17.0 sacks for the New Orleans Saints.
  Fact 0.10: In 1991, Clyde Simmons recorded 19.0 sacks for the Philadelphia Eagles.
  Fact 0.11: In 1991, Neil Smith recorded 15.0 sacks for the Kansas City Chiefs.
  Fact 0.12: In 1991, Kevin Greene recorded 14.0 sacks for the Pittsburgh Steelers.
  Fact 0.13: In 1995, Bryce Paup recorded 17.5 sacks for the Buffalo Bills.
  Fact 0.14: In 1995, Kevin Greene recorded 14.5 sacks for the Carolina Panthers.
  Fact 0.15: In 1995, John Randle recorded 15.5 sacks for the Minnesota Vikings.
  Fact 0.16: In 1998, Michael Sinclair recorded 16.5 sacks for the Seattle Seahawks.
  Fact 0.17: In 1999, Kevin Carter recorded 17.0 sacks for the St. Louis Rams.
  Fact 0.18: In 2000, La'Roi Glover recorded 17.0 sacks for the New Orleans Saints.
  Fact 0.19: In 2000, Michael Strahan recorded 22.5 sacks for the New York Giants.
  Fact 0.20: In 2002, Jason Taylor recorded 18.5 sacks for the Miami Dolphins.
  Fact 0.21: In 2003, Michael Strahan recorded 18.5 sacks for the New York Giants.
  Fact 0.22: In 2003, Dwight Freeney recorded 16.0 sacks for the Indianapolis Colts.
  Fact 0.23: In 2005, Derrick Burgess recorded 16.0 sacks for the Oakland Raiders.
  Fact 0.24: In 2006, Shawne Merriman recorded 17.0 sacks for the San Diego Chargers.
  Fact 0.25: In 2007, Jared Allen recorded 15.5 sacks for the Kansas City Chiefs.
  Fact 0.26: In 2008, DeMarcus Ware recorded 20.0 sacks for the Dallas Cowboys.
  Fact 0.27: In 2009, Elvis Dumervil recorded 17.0 sacks for the Denver Broncos.
  Fact 0.28: In 2009, DeMarcus Ware recorded 15.5 sacks for the Dallas Cowboys.
  Fact 0.29: In 2011, Jared Allen recorded 22.0 sacks for the Minnesota Vikings.
  Fact 0.30: In 2012, J.J. Watt recorded 20.5 sacks for the Houston Texans.
  Fact 0.31: In 2013, Robert Mathis recorded 19.5 sacks for the Indianapolis Colts.
  Fact 0.32: In 2014, Justin Houston recorded 22.0 sacks for the Kansas City Chiefs.
  Fact 0.33: In 2015, J.J. Watt recorded 17.5 sacks for the Houston Texans.
  Fact 0.34: In 2016, Vic Beasley recorded 15.5 sacks for the Atlanta Falcons.
  Fact 0.35: In 2017, Chandler Jones recorded 17.0 sacks for the Arizona Cardinals.
Sentence 1: Chandler James Jones (born February 27, 1990) is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL). Jones was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft. He played college football at Syracuse. He is the younger brother of current UFC Light Heavyweight Champion Jon Jones and of former National Football League (NFL) player Arthur Jones.
  Fact 1.0: Chandler James Jones was born on February 27, 1990.
  Fact 1.1: Chandler James Jones is an American football outside linebacker.
  Fact 1.2: Chandler James Jones plays for the Arizona Cardinals of the National Football League (NFL).
  Fact 1.3: Chandler Jones was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft.
  Fact 1.4: Chandler Jones played college football at Syracuse.
  Fact 1.5: Chandler Jones is the younger brother of current UFC Light Heavyweight Champion Jon Jones.
  Fact 1.6: Chandler Jones is the younger brother of former National Football League (NFL) player Arthur Jones.

Retrieved items:
<item 1>
Clay Matthews Jr.
Matthews was drafted by the Browns out of the University of Southern California with the 12th pick in the first round of the 1978 NFL Draft. Clay was a four -
time Pro Bowler for Cleveland and was a cornerstone of the defense for well over a decade. In 1984, Clay recorded 12.0 sacks. He was present at the infamous
Browns playoff losses known as Red Right 88, The Drive, and The Fumble, that kept some very good teams from appearing in a Super Bowl. One of his most memorable
moments as a Brown was in a playoff game against the Bills on January 6, 1990. Jim Kelly and the high flying Bills offense came to Cleveland for a memorable
shootout. With only seconds left in the 4th quarter and clinging to a 34 - 30 lead, Matthews intercepted a Kelly pass on the Brown's two yard line to seal a
Cleveland victory. After the 1993 season, Clay became an Atlanta Falcon. In 1995 at the age of 39, Matthews started all 16 games for the Falcons.
</item 1>

<item 2>
Chandler Jones
Chandler James Jones (born February 27, 1990) is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL). Jones
was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft. He played college football at Syracuse. He is the younger brother of
current UFC Light Heavyweight Champion Jon Jones and of former National Football League (NFL) player Arthur Jones.
</item 2>

<item 3>
List of National Football League annual sacks leaders
Year Player Sacks Team 1982 Doug Martin * 11.5 Minnesota Vikings Mark Gastineau * 19.0 New York Jets 1984 Mark Gastineau * 22.0 New York Jets 1985 Richard Dent
17.0 Chicago Bears 1986 Lawrence Taylor 20.5 New York Giants Reggie White 21.0 Philadelphia Eagles Reggie White 18.0 Philadelphia Eagles Chris Doleman 21.0
Minnesota Vikings Derrick Thomas 20.0 Kansas City Chiefs 1991 Pat Swilling 17.0 New Orleans Saints Clyde Simmons 19.0 Philadelphia Eagles Neil Smith 15.0 Kansas
City Chiefs Kevin Greene 14.0 Pittsburgh Steelers 1995 Bryce Paup 17.5 Buffalo Bills Kevin Greene 14.5 Carolina Panthers John Randle 15.5 Minnesota Vikings 1998
Michael Sinclair 16.5 Seattle Seahawks 1999 Kevin Carter 17.0 St.
</item 3>

<item 4>
Dorian Smith
Undrafted after two years at Oregon State University, Smith spent three weeks on the Winnipeg Blue Bombers' practice roster in 2008. On February 27, 2009, Smith
signed as a free agent with the Blue Bombers and played 36 games for the blue and gold. He recorded 8 sacks in his rookie season in 2009 and was the Bombers in
2010 when they led the CFL in sacks.
</item 4>

<item 5>
Jeremy Staat
Jeremy Ray Staat (born October 10, 1976) is a former American football defensive end who played for the Pittsburgh Steelers from 1998 and the St. Louis Rams for
two games in 2003. He also played for the Los Angeles Avengers arena football team. He is a United States Marine, and has served in Iraq.
</item 5>

<item 6>
National Football League team captains
Players who have been named a team captain typically have a ``C ''patch on their jerseys. There is a standard design used by all teams participating in the
captaincy program. The patches are in team colors and are worn on the front left or right breast (depending on other patches, etc. worn by the specific team).
The number of stars filled in on the patch represents the number of consecutive years that player has been named captain by that team. If they've been named
captain for longer than four years, the`` C'' on the patch is gold. Some teams (e.g. Pittsburgh and New England) do not have this patch on their jerseys but
still designate captains. In the case of the Green Bay Packers, they would use weekly captains during the regular season, but would switch to assigning captains
whenever they qualify for the playoffs.
</item 6>

<item 7>
Johnson Bademosi
Johnson Bademosi (born July 23, 1990) is an American football cornerback and special teamer for the Houston Texans of the National Football League (NFL). He was
signed by the Cleveland Browns as an undrafted free agent in 2012. He was a member of the football, rugby, and track and field teams at Gonzaga College High
School and went on to play college football for Stanford University.
</item 7>

<item 8>
Richard Tardits
Richard Tardits (born July 30, 1965), is a former American football linebacker for the New England Patriots of the National Football League, and a former rugby
player for the United States national rugby union team. He held the record for most sacks in a career at the University of Georgia, until surpassed by David
Pollack in 2004, and he was referred to as 'Le Sack' by fans because of his French birth.
</item 8>

<item 9>
Clay Matthews Jr.
He was also the oldest player to record a sack at 40 years, 282 days. Matthews was one of the first players to negotiate a large contract going into the NFL.
</item 9>

<item 10>
List of National Football League annual sacks leaders
Louis Rams 2000 La'Roi Glover 17.0 New Orleans Saints Michael Strahan 22.5 New York Giants 2002 Jason Taylor 18.5 Miami Dolphins 2003 Michael Strahan 18.5 New
York Giants Dwight Freeney 16.0 Indianapolis Colts 2005 Derrick Burgess 16.0 Oakland Raiders 2006 Shawne Merriman 17.0 San Diego Chargers 2007 Jared Allen 15.5
Kansas City Chiefs 2008 DeMarcus Ware 20.0 Dallas Cowboys 2009 Elvis Dumervil 17.0 Denver Broncos DeMarcus Ware 15.5 Dallas Cowboys 2011 Jared Allen 22.0
Minnesota Vikings 2012 J.J. Watt 20.5 Houston Texans 2013 Robert Mathis 19.5 Indianapolis Colts 2014 Justin Houston 22.0 Kansas City Chiefs 2015 J.J. Watt 17.5
Houston Texans 2016 Vic Beasley 15.5 Atlanta Falcons 2017 Chandler Jones 17.0 Arizona Cardinals
</item 10>
=== END ITEM id=86388b67f3086a52 ===
