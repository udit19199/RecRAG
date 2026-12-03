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

=== ITEM id=0a53843bf698f2c7 ===
Gold sentences and facts:
Sentence 0: A largely self-educated artist, Paul Kane grew up in Toronto (then known as York) and trained himself by copying European masters on a "Grand Tour" study trip through Europe. He undertook two voyages through the Canadian northwest in 1845 and from 1846 to 1848. The first trip took him from Toronto to Sault Ste. Marie and back. Having secured the support of the Hudson's Bay Company, he set out on a second, much longer voyage from Toronto across the Rocky Mountains to Fort Vancouver and Fort Victoria.
  Fact 0.0: Paul Kane was a largely self-educated artist.
  Fact 0.1: Paul Kane grew up in Toronto, then known as York.
  Fact 0.2: Paul Kane trained himself by copying European masters.
  Fact 0.3: Paul Kane trained himself on a 'Grand Tour' study trip through Europe.
  Fact 0.4: Paul Kane undertook two voyages through the Canadian northwest, in 1845 and from 1846 to 1848.
  Fact 0.5: The first Paul Kane trip took him from Toronto to Sault Ste. Marie and back.
  Fact 0.6: Paul Kane secured the support of the Hudson's Bay Company.
  Fact 0.7: Having secured that support, Paul Kane set out on a second, much longer voyage from Toronto.
  Fact 0.8: The second voyage of Paul Kane crossed the Rocky Mountains to Fort Vancouver and Fort Victoria.
Sentence 1: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 1.0: Casa Loma (Spanish for 'Hill House') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 1.1: Casa Loma is now a historic house museum and landmark.
  Fact 1.2: Casa Loma was constructed from 1911 to 1914.
  Fact 1.3: Casa Loma was constructed as a residence for financier Sir Henry Pellatt.
  Fact 1.4: The architect of Casa Loma was E. J. Lennox.
  Fact 1.5: E. J. Lennox designed several other city landmarks.
  Fact 1.6: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
Sentence 2: Scene in the Northwest: Portrait of John Henry Lefroy, also known as The Surveyor, is a painting by Paul Kane circa 1845. It sold at auction in 2002 for C$5.1 million, making it the most expensive Canadian painting ever sold at that time. It was purchased by media magnate Ken Thomson, who donated it to the Art Gallery of Ontario. The painting depicts British explorer John Henry Lefroy on his successful expedition to map the Magnetic North Pole.
  Fact 2.0: Scene in the Northwest: Portrait of John Henry Lefroy, also known as The Surveyor, is a painting by Paul Kane circa 1845.
  Fact 2.1: The painting sold at auction in 2002 for C$5.1 million.
  Fact 2.2: The painting was the most expensive Canadian painting ever sold at that time.
  Fact 2.3: The painting was purchased by media magnate Ken Thomson.
  Fact 2.4: Ken Thomson donated the painting to the Art Gallery of Ontario.
  Fact 2.5: The painting depicts British explorer John Henry Lefroy.
  Fact 2.6: The painting depicts Lefroy on his successful expedition to map the Magnetic North Pole.

Retrieved items:
<item 1>
Robert Fitz Richard
Robert Fitz Richard (1064–1136) was an Anglo-Norman feudal baron of Little Dunmow, Essex and constable of Baynard's Castle in the City of London. His feudal
barony, the caput of which was at Little Dunmow in Essex, was granted to him by the king after it had been forfeited in 1110 by William Baynard, whose
grandfather Ralph Baynard was the first holder and the builder of Baynard's Castle in the City of London.
</item 1>

<item 2>
Paul Leyden
Paul Augustine Leyden (born 16 December 1972) is an Australian actor, producer and screenwriter. He is best known for playing the role of Simon Frasier on the
daytime soap opera As the World Turns. He played Simon in the 2009 mini series ``Maneater ''. He also had a brief stint on The Young and the Restless as``
Blake''.
</item 2>

<item 3>
Canova Lions
The Canova Lions, located in front of the Corcoran Gallery of Art in Washington, D.C., are copies of a pair of lions sculpted by Antonio Canova in 1792 for the
tomb of Pope Clement XIII in St Peter's in Rome. The originals were sculpted from marble; these were cast in bronze from molds of the originals. The pieces were
installed in 1860.
</item 3>

<item 4>
Hamilton Owen Rendel
Hamilton Owen Rendel (1843–17 September 1902) designed and installed the original raising mechanism of the Tower Bridge while working for Sir W. G. Armstrong
Mitchell & Company of Newcastle upon Tyne.
</item 4>

<item 5>
Buckingham Palace
Various owners leased it from royal landlords and the freehold was the subject of frenzied speculation during the 17th century. By then, the old village of Eye
Cross had long since fallen into decay, and the area was mostly wasteland. Needing money, James I sold off part of the Crown freehold but retained part of the
site on which he established a 4-acre (16,000 m2) mulberry garden for the production of silk. (This is at the northwest corner of today's palace.) Clement
Walker in Anarchia Anglicana (1649) refers to "new-erected sodoms and spintries at the Mulberry Garden at S. James's"; this suggests it may have been a place of
debauchery. Eventually, in the late 17th century, the freehold was inherited from the property tycoon Sir Hugh Audley by the great heiress Mary Davies.
</item 5>

<item 6>
John Trumbull Birthplace
The John Trumbull Birthplace, also known as the Governor Jonathan Trumbull House, is a historic house museum on the Lebanon Green in Lebanon, Connecticut. Built
in 1735 by Joseph Trumbull as a wedding present for his son Jonathan (1710-1785), the house was a center of political and military strategy during the American
Revolutionary War, when Jonathan Trumbull was Governor of Connecticut. It was also the birthplace of John Trumbull (1756-1843), an artist known for his
depictions of the war and its people. The house was designated a National Historic Landmark in 1965.
</item 6>

<item 7>
Mary Birdsall
Her Richmond home is a model of progressive architecture as espoused by Catherine Beecher, and is listed on the National Register of Historic Places. Birdsall
died in Philadelphia in 1894 and was interred at Earlham Cemetery in Richmond.
</item 7>

<item 8>
Hölderlinturm
The Hölderlinturm (English: Hölderlin Tower) is a building located in Tübingen, Germany that served as the place of residence and death in the final years of
poet Friedrich Hölderlin. He lived there from May 3, 1807 until his death in 1843. The building is located on the Neckar riverfront and is one of the most
popularly known sites in Tübingen.
</item 8>

<item 9>
Thomas Prichard Rossiter
Thomas Prichard Rossiter (1818 – 1871) was a 19th-century American artist known for his portraits and paintings of historical scenes.
</item 9>

<item 10>
Staithes group
The group contained renowned artists such as Laura Knight (who kept a studio in the village with her husband and fellow painter Harold Knight), Frederick W.
Jackson, Edward E. Anderson, Joseph R. Bagshawe, Thomas Barrett and James W. Booth.
</item 10>

<item 11>
Woodchuck Lodge
Woodchuck Lodge, also known as John Burroughs Memorial State Historic Site is in Roxbury in the western Catskills of Delaware County, New York, was a summertime
home of naturalist John Burroughs. He is buried here, at the foot of a rock on which he played as a child. From the gravesite one has a panoramic view of
mountains.
</item 11>

<item 12>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 12>

<item 13>
Roy Dotrice
Roy Dotrice, OBE (born 26 May 1923) is a British actor known for his Tony Award - winning Broadway performance in the revival of A Moon for the Misbegotten.
Film audiences know him best for his role as Leopold Mozart in the Oscar - winning film Amadeus. He is also known for narrating the audio book versions of the A
Song of Ice and Fire series.
</item 13>

<item 14>
Casa Loma
Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum
and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other
city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
</item 14>

<item 15>
Eiluned Lewis
Born in Penstrowed near Newtown, Montgomeryshire, Lewis was educated at Levana School, Wimbledon, and Westfield College, London. She had a long period of work
on the "Sunday Times", where she became assistant editor, and from 1944 until her death in 1979 she also wrote for the magazine "Country Life".
</item 15>

<item 16>
Hod Lisenbee
Lisenbee was born on September 23, 1898, in Clarksville, Tennessee, to John M. Lisenbee and Sarah Adiline Lisenbee, both of Clarksville, the second of six
children. He attended Southwestern Presbyterian University, now Austin Peay State University in Clarksville, Tennessee, and he was married to Ms. Carrie West, a
nurse graduate student. Together they had two daughters.
</item 16>

<item 17>
Auguste Levêque
Auguste Levêque (1866 in Nivelles, Walloon Brabant – 1921 in Saint-Josse-ten-Noode) is a Belgian painter influenced both by realism and symbolism. Levêque was
also a sculptor, poet and art theoretician.
</item 17>

<item 18>
Buckingham Palace
Widowed in 1861, the grief-stricken Queen withdrew from public life and left Buckingham Palace to live at Windsor Castle, Balmoral Castle and Osborne House. For
many years the palace was seldom used, even neglected. In 1864, a note was found pinned to the fence of Buckingham Palace, saying: "These commanding premises to
be let or sold, in consequence of the late occupant's declining business." Eventually, public opinion forced the Queen to return to London, though even then she
preferred to live elsewhere whenever possible. Court functions were still held at Windsor Castle, presided over by the sombre Queen habitually dressed in
mourning black, while Buckingham Palace remained shuttered for most of the year.
</item 18>

<item 19>
Edward Mooney House
The Edward Mooney House located at 18 Bowery at the corner of Pell Street in the Chinatown neighborhood of Manhattan, New York City was built between 1785 and
1789 for wealthy butcher Edward Mooney on land he purchased after it was confiscated from British Loyalist James De Lancey.
</item 19>

<item 20>
Cathedral Basilica of Lima
The Basilica Cathedral of Lima, otherwise Lima Cathedral, is a Roman Catholic cathedral located in the Plaza Mayor of downtown Lima, Peru.  Construction began
in 1535, and the building has undergone many reconstructions and transformations since. It retains its colonial structure and facade. It is dedicated to St
John, Apostle and Evangelist.
</item 20>

<item 21>
Lyle R. Wheeler
Lyle Reynolds Wheeler (February 2, 1905 – January 10, 1990) was an American motion picture art director. He received five Academy Awards — for "Gone with the
Wind" (1939), "Anna and the King of Siam" (1946), "The Robe" (1953), "The King and I" (1956) and "The Diary of Anne Frank" (1959).
</item 21>

<item 22>
Arto Monaco
Arto Monaco was born November 15, 1913 in Elizabethtown, New York. He died November 21, 2003 in Upper Jay, New York. He was an artist, theme park designer, toy
designer, and cartoonist. Arto is buried in Mountain View Cemetery located in Upper Jay. His mother was Ida Martin. He is the son of Louis B. Monaco, an Italian
immigrant; Italian restaurant owner and entrepreneur. In 1941, he married Glad Burrell of Au Sable Forks, New York.
</item 22>

<item 23>
Muirhead Bone
Muirhead Bone was born in Glasgow. His parents were the journalist David Drummond Bone (1841–1911) and his wife, Elizabeth Millar Crawford (1847–1886). His
brothers included the journalist James Bone, and the author and mariner Captain Sir David Bone. Muirhead Bone qualified as an architect, before turning to art
and studying at the Glasgow School of Art, originally at evening classes. He began printmaking in 1898, and although his first known print was a lithograph, he
is better known for his etchings and drypoints. His subject matter was principally related to landscapes and architecture, which included urban construction and
demolition sites, Gothic cathedrals and Norman buildings. One of his first exhibited prints was a scene of Ayr Harbour, and the collection of his work held by
the British Museum records his other works based in South Ayrshire, between 1898 and 1916. In 1900 he tried to run art classes in Ayr, from newly built premises
at Wellington Chambers.
</item 23>

<item 24>
John W. Ferguson House
John W. Ferguson House was located in Paterson, Passaic County, New Jersey, United States. The house was built in 1906 and was added to the National Register of
Historic Places on May 23, 1980. The house was demolished in September 1988.
</item 24>

<item 25>
Frédéric Chopin
Chopin's tombstone, featuring the muse of music, Euterpe, weeping over a broken lyre, was designed and sculpted by Clésinger. The expenses of the funeral and
monument, amounting to 5,000 francs, were covered by Jane Stirling, who also paid for the return of the composer's sister Ludwika to Warsaw. Ludwika took
Chopin's heart in an urn, preserved in alcohol, back to Poland in 1850.[n 9] She also took a collection of two hundred letters from Sand to Chopin; after 1851
these were returned to Sand, who seems to have destroyed them.
</item 25>

<item 26>
Old Fort Providence
The buildings have long since decayed but the ruins were excavated in 1969-1971.
</item 26>

<item 27>
Loew's Grand Theatre
Loew's Grand Theater, originally DeGive's Grand Opera House, was a movie theater at the corner of Peachtree and Forsyth Streets in downtown Atlanta, Georgia, in
the United States. It was most famous as the site of the 1939 premiere of "Gone with the Wind", which was attended by the stars of the film, except for the
African Americans who appeared in it, who were also excluded from the souvenir program. (They were to be segregated and be in the "colored-only" regions if they
were to be present in the theaters at all.)
</item 27>

<item 28>
Edwin Lutyens
Sir Edwin Landseer Lutyens, (; ; 29 March 1869 – 1 January 1944) was an English architect known for imaginatively adapting traditional architectural styles to
the requirements of his era. He designed many English country houses, war memorials and public buildings. In his biography, the writer Christopher Hussey wrote,
"In his lifetime (Lutyens) was widely held to be our greatest architect since Wren if not, as many maintained, his superior". The architectural historian Gavin
Stamp described him as "surely the greatest British architect of the twentieth (or of any other) century".
</item 28>

<item 29>
John I, Count of Foix
John I, Count of Foix also known as "Jean de Foix-Grailly" (1382 – 4 May 1436) was Count of Foix from 1428 until his death in 1436. He succeeded his mother
Isabella, Countess of Foix. His father was Archambaud de Grailly.
</item 29>

<item 30>
Lyall Stuart Scott
Lyall Stuart Scott was educated at the High School of Glasgow and Strathallan School, Perthshire; graduating from the University of Glasgow in 1943. Thereafter,
he joined the Royal Army Medical Corps, serving in Italy and Austria, where he was appointed Deputy Assistant Director of Medical Services for the Eighth Army.
</item 30>

<item 31>
Henry Cavendish
Henry Cavendish was born on 10 October 1731 in Nice, where his family was living at the time. His mother was Lady Anne de Grey, fourth daughter of Henry Grey,
1st Duke of Kent, and his father was Lord Charles Cavendish, the third son of William Cavendish, 2nd Duke of Devonshire. The family traced its lineage across
eight centuries to Norman times, and was closely connected to many aristocratic families of Great Britain. Henry's mother died in 1733, three months after the
birth of her second son, Frederick, and shortly before Henry's second birthday, leaving Lord Charles Cavendish to bring up his two sons. Cavendish was styles as
"The Honourable Henry Cavendish".From the age of 11 Henry attended Newcome's School, a private school near London. At the age of 18 (on 24 November 1748) he
entered the University of Cambridge in St Peter's College, now known as Peterhouse, but left three years later on 23 February 1751 without taking a degree (at
the time, a common practice). He then lived with his father in London, where he soon had his own laboratory.
</item 31>

<item 32>
Lionel Casson
Lionel Casson (July 22, 1914 – July 18, 2009) was a classicist, professor emeritus at New York University, and a specialist in maritime history. He earned his
B.A. in 1934 at New York University, and in 1936 became an assistant professor. He went on to earn his Ph.D. there in 1939. In 2005 he was awarded the
Archaeological Institute of America Gold Medal.
</item 32>

<item 33>
Joan Llimona
Joan Llimona i Bruguera (1860-1926) was a Spanish artist who rose to popularity at end of the Romantic movement in Europe, Llimona was a key contributor to the
modernist movement Llimona was born in Barcelona in 1860 and died in 1926 in his hometown of Barcelona. Despite his brief life, Llimona made a lasting impact on
the modernist movement in European art during the early 20th century. Deeply influenced by religion, many of Llimona's works deal with religious scenes and
beliefs and subsequently communicate often controversial religious messages.
</item 33>

<item 34>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 34>

<item 35>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 35>

<item 36>
Alfred, Lord Tennyson
The Right Honourable The Lord Tennyson FRS Alfred Tennyson, 1st Baron Tennyson, by George Frederic Watts (1817 - 1904) 6 August 1809 Somersby, Lincolnshire,
England 6 October 1892 (1892 - 10 - 06) (aged 83) Lurgashall, Sussex, England Resting place Westminster Abbey Occupation Poet Laureate (1850 - 1892) Alma mater
Trinity College, Cambridge (no degree) Literary movement Victorian Spouse Emily Sellwood (m. 1850) Children Hallam Tennyson, 2nd Baron Tennyson Hon. Lionel
Tennyson
</item 36>

<item 37>
Frederic Jones
Frederic Jones (1832 – 8 September 1890) was a New Zealand politician. Originally from England, he settled in the colony in 1863 for health reasons.
</item 37>

<item 38>
John T. Loughran Bridge
The John T. Loughran Bridge carries U.S. Route 9W (US 9W) over Rondout Creek between Kingston and Port Ewen, New York, United States. It also crosses over Ferry
Street on the Kingston side. It is located just downriver from the historic Kingston-Port Ewen Suspension Bridge, which carried 9W until the Loughran Bridge was
constructed. It is just upriver from where the Rondout empties into the Hudson River.
</item 38>

<item 39>
HMS Leeds Castle (P258)
HMS "Leeds Castle" (P258) was a Castle-class patrol ship built by Hall, Russell & Company of Aberdeen, Scotland for the Royal Navy. She was launched in October
1980 and commissioned the following August. She was involved in the 1982 Falklands War, operating between the British territories of Ascension Island, South
Georgia, and the Falkland Islands as a dispatch vessel commanded by Lieutenant-Commander Colin Hamilton.
</item 39>

<item 40>
John W. Rea House
The John W. Rea House is located in Hawthorne, Passaic County, New Jersey, United States. The house was built in 1810 and was added to the National Register of
Historic Places on September 17, 1999.
</item 40>

<item 41>
John, King of England
John remained Lord of Ireland throughout his reign. He drew on the country for resources to fight his war with Philip on the continent. Conflict continued in
Ireland between the Anglo-Norman settlers and the indigenous Irish chieftains, with John manipulating both groups to expand his wealth and power in the country.
During Richard's rule, John had successfully increased the size of his lands in Ireland, and he continued this policy as king. In 1210 the king crossed into
Ireland with a large army to crush a rebellion by the Anglo-Norman lords; he reasserted his control of the country and used a new charter to order compliance
with English laws and customs in Ireland. John stopped short of trying to actively enforce this charter on the native Irish kingdoms, but historian David
Carpenter suspects that he might have done so, had the baronial conflict in England not intervened. Simmering tensions remained with the native Irish leaders
even after John left for England.
</item 41>

<item 42>
Helen French (architect)
Helen Douglass French (1900–1994) was an American architect. She worked together and independently with her husband, landscape architect Prentiss French. Helen
French was born Helen Douglass in Arlington, Massachusetts in 1900. She earned her graduate degree in architecture at the Cambridge School of Architecture and
Landscape Architecture, Massachusetts in 1921. After school, she worked at various firms in Boston and eventually traveled to Europe, where she studied at the
Ecole des Beaux Arts, returning to the United States in 1927. That year, she married Prentiss French and the couple operated a private practice in Boston and
Stockbridge, Massachusetts until 1932 when they relocated to Sarasota, Florida. They worked with architect Clarence Martin for ten years while in Sarasota. The
couple then moved to San Francisco when Prentiss was employed by the U.S. Army Corps of Engineers during World War II. There, French received her California
certification in 1946. The couple worked in the same office in San Francisco until the 1960s, working together and independently on projects throughout Northern
California.
</item 42>

<item 43>
Henry Scott Holland
While at St Paul's Cathedral Holland delivered a sermon in May 1910 following the death of King Edward VII, titled Death the King of Terrors, in which he
explores the natural but seemingly contradictory responses to death: the fear of the unexplained and the belief in continuity. It is from his discussion of the
latter that perhaps his best - known writing, Death is nothing at all, is drawn:
</item 43>

<item 44>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 44>

<item 45>
Buckingham Palace
At the centre of this wing is the famous balcony with the Centre Room behind its glass doors. This is a Chinese-style saloon enhanced by Queen Mary, who,
working with the designer Sir Charles Allom, created a more "binding" Chinese theme in the late 1920s, although the lacquer doors were brought from Brighton in
1873. Running the length of the piano nobile of the east wing is the great gallery, modestly known as the Principal Corridor, which runs the length of the
eastern side of the quadrangle. It has mirrored doors, and mirrored cross walls reflecting porcelain pagodas and other oriental furniture from Brighton. The
Chinese Luncheon Room and Yellow Drawing Room are situated at each end of this gallery, with the Centre Room obviously placed in the centre.
</item 45>

<item 46>
Scene in the Northwest: Portrait of John Henry Lefroy
Scene in the Northwest: Portrait of John Henry Lefroy, also known as The Surveyor, is a painting by Paul Kane circa 1845. It sold at auction in 2002 for C$5.1
million, making it the most expensive Canadian painting ever sold at that time. It was purchased by media magnate Ken Thomson, who donated it to the Art Gallery
of Ontario. The painting depicts British explorer John Henry Lefroy on his successful expedition to map the Magnetic North Pole.
</item 46>

<item 47>
J. Stuart Wells House
J. Stuart Wells House, now the Ernest H. Parsons Funeral Home, is a historic home located at Binghamton in Broome County, New York, USA. It was built in
1867-1870 and designed by the noted New York State architect Isaac G. Perry. It is a -story brick dwelling on a cut stone foundation and topped by a hipped,
cross-gabled roof. It was expanded in the 1940s-1950s and features a wrap-around porch. Also on the property is a 2-story brick carriage house.
</item 47>

<item 48>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 48>

<item 49>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 49>

<item 50>
Art Annex
The Art Annex is a historic building on the campus of the University of New Mexico in Albuquerque, New Mexico. Built in 1926, it originally served as the
university's library. The building was designed by Trost & Trost and Elson H. Norris and features a Mayan-influenced hybrid form of Pueblo Revival architecture.
It was listed in the New Mexico State Register of Cultural Properties in 1975 and the National Register of Historic Places in 1988.
</item 50>

<item 51>
John Henry, an American Legend
John Henry, an American Legend is a 1965 children's picture book by American author and illustrator Ezra Jack Keats In this book, it shows that John Henry, a
hard working miner tries to beat the steam drill. He used a 20-pound hammer against a steam drill. Whoever won would get 100 dollars and new clothes. In the end
John Henry won the competition, but he also broke inside. He puts his hammer on top of his chest and dies in honor. "A man ain't nothin' but a man".
</item 51>

<item 52>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 52>

<item 53>
James W. Clise House
The James W. Clise House is a house located within Marymoor Park in Redmond, Washington, United States, listed on the National Register of Historic Places.
</item 53>

<item 54>
Saint Barthélemy
Among the notable structures in the town are the three forts built by the Swedes for defense purposes. One of these forts, known as Fort Oscar (formerly Gustav
Adolph), which overlooks the sea is located on the far side of La Pointe. However, the ruins have been replaced by a modern military building which now houses
the local gendarmerie. The other fort known as Fort Karl now presents a very few ruins. The third fort built by the Swedes is the Fort Gustav, which is also
seen in ruins strewn around the weather station and the Light House. The fort built in 1787 over a hill slope has ruins of ramparts, guardhouse, munitions
depot, wood-burning oven and so forth.
</item 54>

<item 55>
Westminster Abbey
The chapter house was built concurrently with the east parts of the abbey under Henry III, between about 1245 and 1253. It was restored by Sir George Gilbert
Scott in 1872. The entrance is approached from the east cloister walk and includes a double doorway with a large tympanum above.
</item 55>

<item 56>
Lair of the Lion
Lair of the Lion is a paranormal/romance written by American author Christine Feehan. Unlike most for her other works, this novel is not part of an ongoing
series and isn’t set in the present day. "Lair of the Lion" is set in Italy.
</item 56>

<item 57>
Francis I of France
He was a recurring character in the Showtime series The Tudors, opposite Jonathan Rhys Meyers as Henry VIII and Natalie Dormer as Anne Boleyn. Francis is played
by French actor, Emmanuel Leconte.
</item 57>

<item 58>
Arthur's Seat
Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335
million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky
crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and
the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
</item 58>

<item 59>
Westminster Abbey
King Edward's Chair (or St Edward's Chair), the throne on which English and British sovereigns have been seated at the moment of coronation, is housed within
the abbey and has been used at every coronation since 1308. From 1301 to 1996 (except for a short time in 1950 when it was temporarily stolen by Scottish
nationalists), the chair also housed the Stone of Scone upon which the kings of Scots are crowned. Although the Stone is now kept in Scotland, in Edinburgh
Castle, at future coronations it is intended that the Stone will be returned to St Edward's Chair for use during the coronation ceremony.[citation needed]
</item 59>

<item 60>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 60>

<item 61>
Paul Kane
A largely self-educated artist, Paul Kane grew up in Toronto (then known as York) and trained himself by copying European masters on a "Grand Tour" study trip
through Europe. He undertook two voyages through the Canadian northwest in 1845 and from 1846 to 1848. The first trip took him from Toronto to Sault Ste. Marie
and back. Having secured the support of the Hudson's Bay Company, he set out on a second, much longer voyage from Toronto across the Rocky Mountains to Fort
Vancouver and Fort Victoria.
</item 61>

<item 62>
Château de Chalmazel
The Château de Chalmazel, or Château des Talaru is a castle situated in the "commune" of Chalmazel, in the Loire "département" of France. It is located in the
Haut-Forez, between the towns of Saint-Étienne and Thiers. Its name in medieval times was "Saint-Jehan-des-Neiges". The castle dominates the valley of the
Lignon and it was built to be an impregnable fortress on the instructions of the Count of Forez.
</item 62>

<item 63>
Cork (city)
Cork features architecturally notable buildings originating from the Medieval to Modern periods. The only notable remnant of the Medieval era is the Red Abbey.
There are two cathedrals in the city; St. Mary's Cathedral and Saint Fin Barre's Cathedral. St Mary's Cathedral, often referred to as the North Cathedral, is
the Catholic cathedral of the city and was begun in 1808. Its distinctive tower was added in the 1860s. St Fin Barre's Cathedral serves the Protestant faith and
is possibly the more famous of the two. It is built on the foundations of an earlier cathedral. Work began in 1862 and ended in 1879 under the direction of
architect William Burges.
</item 63>

<item 64>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 64>

<item 65>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 65>

<item 66>
New Castle Northwest, Pennsylvania
New Castle Northwest is a census-designated place (CDP) in Lawrence County, Pennsylvania, United States. The population was 1,413 at the 2010 census.
</item 66>

<item 67>
Rhoda Delaval
Rhoda Delaval was born on 1 July 1725 to Captain Francis Blake Delaval (the elder) and Rhoda Apreece and baptized at St George's, Hanover Square in London on 22
July 1725. She was their oldest daughter of 12 children. Her siblings were Anne Hussey, Mary Elizabeth, Sarah, Robert, George, Henry, Ralph, Francis, Edward,
Thomas, John. Two years after her birth, her brother, Sir Francis Blake Delaval (the younger) (1727–1771) was born. A brother George, who died as a young adult,
also pursued the art of painting with her instructor, Arthur Pond. She was known to be a talented, beautiful woman. One of her sisters was Sarah, Countess of
Mexborough.
</item 67>

<item 68>
Woman with a Lute
Woman with a Lute, also known as Woman with a Lute Near a Window, is a painting created about 1662–1663 by Dutch painter Johannes Vermeer and now at the
Metropolitan Museum of Art in New York.
</item 68>

<item 69>
Raglan Squire
Raglan Squire, the eldest son of the poet and critic J C (later Sir John) Squire, was born in London and educated at Blundell's School in Tiverton and at St
John's College, Cambridge to read Architecture. Upon graduation Rag spent a year working on building sites, followed by four years working in architects'
offices and studying part-time for his RIBA exams at the Regent Street Polytechnic's evening classes in the early 1930s.
</item 69>

<item 70>
Charles Goring, 2nd Earl of Norwich
Charles Goring, 2nd Earl of Norwich (1615 – 3 March 1671) was an English soldier and aristocrat, the second son of Sir George Goring. Like his father and
brother, he fought for the King in the English Civil War, being colonel of a regiment of horse at the Battle of Langport in 1645. After the death of his elder
brother, General Lord Goring in 1658, he was styled Lord Goring. He married Alice, relict of Thomas Baker esquire of Forest House (afterwards named Goring
House), in Leyton, Essex, the eldest daughter of Robert Leman of Brightwell, Suffolk in 1659, and inherited his father's estate and titles in 1663. The 2nd Earl
died without issue in 1671 and all his titles became extinct. His tomb is in the Parish Church of St Mary the Virgin, Leyton, then in the county of Essex.
</item 70>

<item 71>
Frank T. and Polly Lewis House
The Frank T. and Polly Lewis House is located in Lodi, Wisconsin, United States. It was added to the National Register of Historic Places in 2009. The house is
located within the Portage Street Historic District.
</item 71>

<item 72>
Nicholas Carriger Estate
The Nicholas Carriger Estate (16-acre) is a collection of buildings located in Sonoma, California, United States. The estate consists of three buildings: the
main house built in 1847, a small house, which is a replica of the main house, built in 1860, and a winery, built in 1875. The main house and the Little
Carriger house fall in the architectural Greek revival style. There also is a locally quarried "candy rock" stone small building next to the main house that may
have been used as an ice house. The everflowing Yulupa Spring, which supplied water to the houses and is still flowing, is a short walk along a hillside pathway
from the main house. In 1979 the estate was designated a California Historical Landmark, and in 2001, it was added to the National Register of Historic Places.
</item 72>

<item 73>
Richard Rawle
Richard Rawle was born in 1812 and educated at Trinity College, Cambridge. After graduation, he was ordained in 1839 and accepted the rectory of Cheadle,
Staffordshire. From 1847 to 1864 he was Principal of Codrington College Barbados and then (until his elevation to the Episcopate) Vicar of Tamworth. He died on
10 May 1889.
</item 73>

<item 74>
The Feast in the House of Levi
The Feast in the House of Levi or Christ in the House of Levi is a 1573 painting by Italian painter Paolo Veronese and one of the largest canvases of the 16th
century, measuring . It is now in the Gallerie dell'Accademia in Venice. It was painted by Veronese for the rear wall of the refectory of the Basilica di Santi
Giovanni e Paolo, a Dominican friary, as a "Last Supper", to replace an earlier work by Titian destroyed in the fire of 1571.
</item 74>

<item 75>
Geoffrey Drake
Geoffrey Drake (1911–1995) was an English production designer and art director. He was nominated for an Academy Award in the category Best Art Direction for the
film "Young Winston".
</item 75>

<item 76>
Florimond Claude, Comte de Mercy-Argenteau
He was in Paris during the turbulent years that led up to the French Revolution, and gave powerful aid to the finance ministers Loménie de Brienne and Necker.
In 1792, he became governor-general of the Austrian Netherlands, which had just been reduced to obedience by Austria. There, his ability and experience made him
a very successful ruler. Although at first in favor of moderate courses, Mercy-Argenteau supported the action of Austria in making war upon its former ally
after the outbreak of the French Revolution, and in July 1794, he was appointed Austrian ambassador to Britain, but he died a few days after his arrival in
London.
</item 76>

<item 77>
Charles Lamy
Charles Lamy (28 August 1857 – 15 June 1940) was a French actor. He was often cast to play aristocratic characters.
</item 77>

<item 78>
Pidhirtsi Castle
Pidhirtsi Castle (; ) is a residential castle-fortress located in the village of Pidhirtsi in Lviv Oblast (province) western Ukraine, located eighty kilometers
east of Lviv. It was constructed by Guillaume Le Vasseur de Beauplan between 1635–1640 by order of the Polish-Lithuanian Commonwealth's Grand Crown Hetman
Stanisław Koniecpolski, on the place of the older fortress. The castle was then part of the Kingdom of Poland and it is regarded as the most valuable of
palace-garden complexes in the eastern borderlands (Kresy Wschodnie) of the former Polish-Lithuanian Commonwealth.
</item 78>

<item 79>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 79>

<item 80>
Fremont Correctional Facility
Fremont Correctional Facility (FCF) is a state prison located in the East Canon prison complex in Fremont County, just east of Canon City, Colorado.
</item 80>

<item 81>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 81>

<item 82>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 82>

<item 83>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 83>

<item 84>
GWR 4073 Class 5043 Earl of Mount Edgcumbe
The GWR 4073 Class 5043 "Earl of Mount Edgcumbe" is a steam locomotive of the GWR 'Castle' Class, built in March 1936. It was originally named "Barbury Castle",
and was renamed "Earl of Mount Edgcumbe" in September 1937 (the name coming from the GWR Dukedog Class no 3200/9000). It had a double chimney and 4 row
superheater fitted in October 1958.
</item 84>

<item 85>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 85>

<item 86>
Lockroy
Born in Turin as the son of Baron General Henri Simon, who forbade his son's use of his surname in an artistic career, Joseph-Philippe Simon began as an actor
under the pseudonym Lockroy at the Odéon-Théâtre de l'Europe and the Comédie-Française in Paris before devoting himself entirely to writing. For a few months in
1848 he served as provisional administrator of the Comédie-Française.
</item 86>

<item 87>
Museu d'Art Jaume Morera
The Museu d'Art Jaume Morera (Jaume Morera Art Museum) is a museum in Lleida (Catalonia) created by the Diputació de Lleida and the Lleida City Council ("La
Paeria") with the collaboration of the painter Jaume Morera i Galícia. It is the museum of modern and contemporary art of the city of Lleida. Today is
municipally owned and receives financial support from the "Diputació de Lleida" and the Department of Culture of the Generalitat of Catalonia. Its entrance is
free.
</item 87>

<item 88>
Found Drowned
Found Drowned is an oil painting by George Frederic Watts, c. 1850, inspired by Thomas Hood's 1844 poem "The Bridge of Sighs".
</item 88>

<item 89>
A Winter Scene with Skaters near a Castle
A Winter Scene with Skaters near a Castle is an oil-on-oak painting undertaken between 1608 and 1609 by the Dutch artist Hendrick Avercamp.
</item 89>

<item 90>
Fonthill (house)
Fonthill, also known as Fonthill Castle, was the home of the American archeologist and tile maker Henry Chapman Mercer, in Doylestown, Pennsylvania.
</item 90>

<item 91>
Ranald MacDonald of Smerby
Ranald MacDonald of Smerby, also known as Ranald MacJames () was a son of James MacDonald, 6th of Dunnyveg and Agnes Campbell, daughter of Colin Campbell, 3rd
Earl of Argyll. He was granted Smerby Castle from his father. He was a hostage for the good behaviour of his family together with his nephew James held by Sir
Lachlan Mor Maclean. He was in charge of the garrison of troops within Loch Gorm Castle and surrendered the castle to Sir John Campbell of Cawdor on 28 January
1615. Ranald died in 1616, and was buried at Saddell Abbey.
</item 91>

<item 92>
York, Upper Canada
The Town of York was the second capital of the district of Upper Canada and the predecessor to Toronto (1834). It was established in 1793 by Lieutenant -
Governor John Graves Simcoe as a ``temporary ''location for the capital of Upper Canada, while he made plans to build a capital near today's London, Ontario.
Simcoe renamed the location York after Prince Frederick, Duke of York and Albany, George III's second son. Simcoe gave up his plan to build a capital at London,
and York became the permanent capital of Upper Canada on February 1, 1796. That year Simcoe returned to Britain and was temporarily replaced by Peter Russell.
</item 92>

<item 93>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 93>

<item 94>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 94>

<item 95>
Col. Crawford Burn Site Monument
The Colonel Crawford Burn Site Monument is a war monument in rural Wyandot County, Ohio, United States. Placed in the 1870s, it commemorates the death by
burning of Colonel William Crawford during the concluding years of the American Revolution. The stone monument itself was long the subject of local interest,
and it has been named a historic site.
</item 95>

<item 96>
Defot Creek
Defot Creek is a creek located in the Stikine Region of British Columbia. The creek is a tributary of the west fork of the Canyon River. Defot Creek is located
north west of Dease Lake. The creek came to prominence when John Defot discovered gold there in 1878. Two hundred miners moved into the region and created a
camp called Defot. Defot was mined using wing damming and sluicing. By 1880 fewer than 40 miners remained at the creek as the gold supply dwindled.
</item 96>

<item 97>
Allandale (Toronto)
Allandale is a historic house in Toronto, Ontario, Canada. It was built by prominent brewer Enoch Turner in 1856 on Sherbourne Street just north of Dundas St..
When it was built this was the fringe of the town, and the house is rural in appearance with a style common to rural Ontario in this period. The house was named
after William Allan, who had owned the large Moss Park estate upon which the house was built.
</item 97>

<item 98>
Portrait of a Young Englishman
Portrait of a Young Englishman ("Portrait of a Young Man with Grey Eyes") is a 1540–45 portrait by Titian, now held in the Palazzo Pitti. Its subject is
unidentified, but may be Henry Howard, Ottavio Farnese or Ippolito Rominaldi.
</item 98>

<item 99>
The Last Sleep of Arthur in Avalon
The Last Sleep of Arthur in Avalon is a painting by Edward Burne-Jones, started in 1881. The massive painting measures 279 cm × 650 cm, and is widely considered
to be Burne-Jones's "magnum opus".
</item 99>

<item 100>
Ludwig von Lahnstein
Ludwig von Lahnstein is a fictional character of the German soap opera "Verbotene Liebe (Forbidden Love)". The character is played by actor Krystian Martinek.
He appeared from 22 December 2009 to the character's death on 23 April 2013.
</item 100>
=== END ITEM id=0a53843bf698f2c7 ===
