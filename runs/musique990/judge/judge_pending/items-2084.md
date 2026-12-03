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

=== ITEM id=a884a0165dc869ee ===
Gold sentences and facts:
Sentence 0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 0.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 0.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 0.2: Myanmar lies along the Indian and Eurasian Plates, to the southeast of the Himalayas.
  Fact 0.3: Myanmar has the Bay of Bengal to its west.
  Fact 0.4: Myanmar has the Andaman Sea to its south.
  Fact 0.5: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 1: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 1.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 1.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 1.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 1.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 1.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern.
  Fact 1.5: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 2: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 2.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 2.1: The dynasty defeated Siam in 1614.
  Fact 2.2: The dynasty restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 2.3: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 2.4: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 2.5: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 2.6: The trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 2.7: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 2.8: From the 1720s onward, the kingdom had a nagging rebellion in Lan Na.
  Fact 2.9: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 2.10: Hanthawaddy forces sacked Ava in 1752.
  Fact 2.11: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 3: A Magne is a village in south-eastern Laos near the border with Vietnam. It is located in Sa Mouay District in Saravane Province.
  Fact 3.0: A Magne is a village in south-eastern Laos.
  Fact 3.1: A Magne is near the border with Vietnam.
  Fact 3.2: A Magne is located in Sa Mouay District.
  Fact 3.3: A Magne is located in Saravane Province.

Retrieved items:
<item 1>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 1>

<item 2>
Somalis
In 1975, the most prominent government reforms regarding family law in a Muslim country were set in motion in the Somali Democratic Republic, which put women
and men, including husbands and wives, on complete equal footing. The 1975 Somali Family Law gave men and women equal division of property between the husband
and wife upon divorce and the exclusive right to control by each spouse over his or her personal property.
</item 2>

<item 3>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 3>

<item 4>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 4>

<item 5>
History of South Sudan
The lack of formal authority was filled in the 1850s by a set of powerful merchant princes. In the east Muhammad Ahmad al-Aqqad controlled much land, but the
most powerful was Al-Zubayr Rahma Mansur who came to control the Bahr el Ghazal and other parts of South Sudan. Al-Zubayr was a merchant from Khartoum, who
hired his own private army and marched south.
</item 5>

<item 6>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 6>

<item 7>
Mali
Although Mali has enjoyed a reasonably good inter-ethnic relationships based on the long history of coexistence, some hereditary servitude and bondage
relationship exist, as well as ethnic tension between settled Songhai and nomadic Tuaregs of the north. Due to a backlash against the northern population after
independence, Mali is now in a situation where both groups complain about discrimination on the part of the other group. This conflict also plays a role in the
continuing Northern Mali conflict where there is a tension between both Tuaregs and the Malian government, and the Tuaregs and radical Islamists who are trying
to establish sharia law.
</item 7>

<item 8>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 8>

<item 9>
Mint (facility)
At about the same time, coins and mints appeared independently in China and spread to Korea and Japan. The manufacture of coins in the Roman Empire, dating from
about the 4th century BC, significantly influenced later development of coin minting in Europe.
</item 9>

<item 10>
Mali
In the late 14th century, the Songhai gradually gained independence from the Mali Empire and expanded, ultimately subsuming the entire eastern portion of the
Mali Empire. The Songhai Empire's eventual collapse was largely the result of a Moroccan invasion in 1591, under the command of Judar Pasha. The fall of the
Songhai Empire marked the end of the region's role as a trading crossroads. Following the establishment of sea routes by the European powers, the trans-Saharan
trade routes lost significance.
</item 10>

<item 11>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 11>

<item 12>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 12>

<item 13>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 13>

<item 14>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 14>

<item 15>
Mexican War of Independence
On September 27, 1821 the Army of the Three Guarantees entered Mexico City, and the following day Iturbide proclaimed the independence of the Mexican Empire, as
New Spain was henceforth to be called. The Treaty of Córdoba was not ratified by the Spanish Cortes. Iturbide included a special clause in the treaty that left
open the possibility for a criollo monarch to be appointed by a Mexican congress if no suitable member of the European royalty would accept the Mexican crown.
Half of the new government employees appointed were Iturbide's followers.
</item 15>

<item 16>
Coinage of India
The Gupta Empire produced large numbers of gold coins depicting the Gupta kings performing various rituals, as well as silver coins clearly influenced by those
of the earlier Western Satraps by Chandragupta II.
</item 16>

<item 17>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 17>

<item 18>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 18>

<item 19>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 19>

<item 20>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 20>
=== END ITEM id=a884a0165dc869ee ===

=== ITEM id=fc440ce3bead15a1 ===
Gold sentences and facts:
Sentence 0: In 2015 the National Gallery of Art loaned the "Small Cowper Madonna" to the Worcester Art Museum in Massachusetts (U.S.) to be exhibited alongside "The Virgin and Child (The Northbrook Madonna)". The Northbrook Madonna is in the Worcester Art Museum's permanent collection and was once attributed to Raphael. One hope of the exhibition was to identify the Master of the Northbrook Madonna.
  Fact 0.0: In 2015 the National Gallery of Art loaned the "Small Cowper Madonna" to the Worcester Art Museum in Massachusetts (U.S.).
  Fact 0.1: The Small Cowper Madonna was loaned to be exhibited alongside "The Virgin and Child (The Northbrook Madonna)".
  Fact 0.2: The Northbrook Madonna is in the Worcester Art Museum's permanent collection.
  Fact 0.3: The Northbrook Madonna was once attributed to Raphael.
  Fact 0.4: One hope of the 2015 exhibition was to identify the Master of the Northbrook Madonna.
Sentence 1: The National Gallery of Art, and its attached Sculpture Garden, is a national art museum in Washington, D.C., located on the National Mall, between 3rd and 9th Streets, at Constitution Avenue NW. Open to the public and free of charge, the museum was privately established in 1937 for the American people by a joint resolution of the United States Congress. Andrew W. Mellon donated a substantial art collection and funds for construction. The core collection includes major works of art donated by Paul Mellon, Ailsa Mellon Bruce, Lessing J. Rosenwald, Samuel Henry Kress, Rush Harrison Kress, Peter Arrell Browne Widener, Joseph E. Widener, and Chester Dale. The Gallery's collection of paintings, drawings, prints, photographs, sculpture, medals, and decorative arts traces the development of Western Art from the Middle Ages to the present, including the only painting by Leonardo da Vinci in the Americas and the largest mobile created by Alexander Calder.
  Fact 1.0: The National Gallery of Art, and its attached Sculpture Garden, is a national art museum in Washington, D.C.
  Fact 1.1: The National Gallery of Art is located on the National Mall, between 3rd and 9th Streets, at Constitution Avenue NW.
  Fact 1.2: The National Gallery of Art is open to the public and free of charge.
  Fact 1.3: The National Gallery of Art was privately established in 1937 for the American people.
  Fact 1.4: The National Gallery of Art was established by a joint resolution of the United States Congress.
  Fact 1.5: Andrew W. Mellon donated a substantial art collection to the National Gallery of Art.
  Fact 1.6: Andrew W. Mellon donated funds for construction of the National Gallery of Art.
  Fact 1.7: The core collection of the National Gallery of Art includes major works donated by Paul Mellon, Ailsa Mellon Bruce, Lessing J. Rosenwald, Samuel Henry Kress, Rush Harrison Kress, Peter Arrell Browne Widener, Joseph E. Widener, and Chester Dale.
  Fact 1.8: The Gallery's collection of paintings, drawings, prints, photographs, sculpture, medals, and decorative arts traces the development of Western Art from the Middle Ages to the present.
  Fact 1.9: The National Gallery of Art has the only painting by Leonardo da Vinci in the Americas.
  Fact 1.10: The National Gallery of Art has the largest mobile created by Alexander Calder.

Retrieved items:
<item 1>
San Francesco al Prato Resurrection
The San Francesco al Prato Resurrection is a painting by the Italian Renaissance painter Pietro Perugino, dating to c. 1499. It is housed in the Pinacoteca
Vaticana, Rome.
</item 1>

<item 2>
Violante (Titian)
Violante is an oil painting attributed to Titian, dated to around 1515 and now held at the Kunsthistorisches Museum in Vienna.
</item 2>

<item 3>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 3>

<item 4>
Autumn Leaves (painting)
Autumn Leaves (1856) is a painting by John Everett Millais exhibited at the Royal Academy in 1856. It was described by the critic John Ruskin as "the first
instance of a perfectly painted twilight." Millais' wife Effie wrote that he had intended to create a picture that was "full of beauty and without a subject".
</item 4>

<item 5>
The Vision of Constantine (Bernini)
The Vision of Constantine is an equestrian sculpture by the Italian artist Gian Lorenzo Bernini, located in the Scala Regia by St. Peter's Basilica in Vatican
City. Originally commissioned as a free standing work of art within St. Peter's itself, the sculpture was finally unveiled in 1670 as an integral part of the
Scala Regia - Bernini's redesigned stairway between St. Peter's Basilica and the Vatican Palace. Unlike other large works by Bernini, art historians have
suggested that this work was almost entirely undertaken by him - no other sculptors have been recorded as receiving payment. Bernini's overall fee was 7,000
Roman scudi.
</item 5>

<item 6>
Portrait of Greta Moll
Portrait of Greta Moll is a painting by Henri Matisse from 1908. It is part of the National Gallery collection and is on display at the National Gallery in
London.
</item 6>

<item 7>
Tjaarke Maas
Tjaarke Maas started to paint since her early childhood, in Tasmania, Australia, where her family had immigrated from the Netherlands. At the age of 17 she came
back to Europe and went to Willem de Kooning Academy in Rotterdam, and later continued her studies in New York, where she was introduced to the art of icon
painting. The Russian sacred art, literature and philosophy greatly influenced Maas' life and work.
</item 7>

<item 8>
Buckingham Palace
At the centre of this wing is the famous balcony with the Centre Room behind its glass doors. This is a Chinese-style saloon enhanced by Queen Mary, who,
working with the designer Sir Charles Allom, created a more "binding" Chinese theme in the late 1920s, although the lacquer doors were brought from Brighton in
1873. Running the length of the piano nobile of the east wing is the great gallery, modestly known as the Principal Corridor, which runs the length of the
eastern side of the quadrangle. It has mirrored doors, and mirrored cross walls reflecting porcelain pagodas and other oriental furniture from Brighton. The
Chinese Luncheon Room and Yellow Drawing Room are situated at each end of this gallery, with the Centre Room obviously placed in the centre.
</item 8>

<item 9>
Post-painterly abstraction
Post-painterly abstraction is a term created by art critic Clement Greenberg as the title for an exhibit he curated for the Los Angeles County Museum of Art in
1964, which subsequently travelled to the Walker Art Center and the Art Gallery of Toronto.
</item 9>

<item 10>
Crucifixion (Titian)
The Crucifixion is a life sized painting by the Venetian artist Titian, completed in 1558 and presently hanging in the sanctuary of the church of San Domenico,
Ancona. Jesus Christ is shown crucified, with Saint Mary and Saint John standing either side of the cross in the "Stabat Mater" tradition. The kneeling figure
is of Saint Dominic. The canvas was completed during Titian's fifth decade of painting, and is one of the works marking a shift toward his extensive exploration
of tragedy and human suffering.
</item 10>

<item 11>
San Angelo Museum of Fine Arts
The San Angelo Museum of Fine Arts is an art museum serving 14 counties located in San Angelo, Texas. The museum features a growing permanent collection and is
home to traveling exhibitions. In addition, it features a research library, an education wing, a rooftop sculpture collection, and community meeting space.
</item 11>

<item 12>
Small Cowper Madonna
In 2015 the National Gallery of Art loaned the "Small Cowper Madonna" to the Worcester Art Museum in Massachusetts (U.S.) to be exhibited alongside "The Virgin
and Child (The Northbrook Madonna)". The Northbrook Madonna is in the Worcester Art Museum's permanent collection and was once attributed to Raphael. One hope
of the exhibition was to identify the Master of the Northbrook Madonna.
</item 12>

<item 13>
Christ on the Cross
Christ on the Cross, Christ between the two murderers or Le Coup de Lance is a 1620 painting of the Crucifixion of Jesus by Peter Paul Rubens, originally
intended for the Convent of the Friars Minor. It is now in the Koninklijnk Museum voor Schone Kunsten in Antwerp.
</item 13>

<item 14>
National Gallery of Art
The National Gallery of Art, and its attached Sculpture Garden, is a national art museum in Washington, D.C., located on the National Mall, between 3rd and 9th
Streets, at Constitution Avenue NW. Open to the public and free of charge, the museum was privately established in 1937 for the American people by a joint
resolution of the United States Congress. Andrew W. Mellon donated a substantial art collection and funds for construction. The core collection includes major
works of art donated by Paul Mellon, Ailsa Mellon Bruce, Lessing J. Rosenwald, Samuel Henry Kress, Rush Harrison Kress, Peter Arrell Browne Widener, Joseph E.
Widener, and Chester Dale. The Gallery's collection of paintings, drawings, prints, photographs, sculpture, medals, and decorative arts traces the development
of Western Art from the Middle Ages to the present, including the only painting by Leonardo da Vinci in the Americas and the largest mobile created by Alexander
Calder.
</item 14>

<item 15>
Annunciation with St. Margaret and St. Ansanus
The Annunciation with St. Margaret and St. Ansanus is a painting by the Italian Gothic artists Simone Martini and Lippo Memmi, now housed in the Uffizi Gallery
in Florence, Italy. It is a wooden triptych painted in tempera and gold, with a central panel having double size. Considered Martini's masterwork and one of the
most outstanding works of Gothic painting, the work was originally painted for a side altar in the Siena Cathedral.
</item 15>

<item 16>
Madonna of the Small Trees
The Madonna of the Small Trees (Italian: "Madonna degli Alberetti") is an oil on panel painting by Italian Renaissance artist Giovanni Bellini, executed in
1487. It is housed in the Gallerie dell'Accademia in Venice.
</item 16>

<item 17>
Santa Maria in Porto Altarpiece
The Santa Maria in Porto Altarpiece is a painting by the Italian Renaissance painter Ercole de' Roberti, executed in 1479-1481 and housed in the Pinacoteca di
Brera, Milan, northern Italy.
</item 17>

<item 18>
Ansidei Madonna
Both the main painting, ""Ansidei Madonna"", and the predella ""Saint John the Baptist Preaching"", are located at the National Gallery in London.
</item 18>

<item 19>
The Entombment (Titian, 1559)
The Entombment is a 1559 painting by Titian, commissioned by Philip II of Spain. In this painting, Tizian uses the mature style characterized by the use of
broad brushwork and brilliant colours. The figure holding Christ body is Nicodemus, the Jewish elder that secretly visited Jesus at night to learn about his
teachings. The figure of Nicodemus bears the traits of the artist himself. This could have been inspired by Michelangelo's idea in his unfinished Pietà from
1550, depicting himself as Nicodemus, supporting the body of Christ displayed in the Cathedral in Florence. The stone sarcophagus where Christ body is placed is
decorated with depictions of Cain and Abel and the Sacrifice of Isaac - themes that according to the Christian faith predicted the sacrifice of Jesus.
</item 19>

<item 20>
Medici Madonna
The Medici Madonna is a marble sculpture carved by Italian Renaissance master Michelangelo Buonarroti that measures about 88.98 inches (226 cm) in height.
Dating from 1521–1534 the sculpture is a piece of the altar decoration of the "Sagrestia Nuova" in the Basilica of San Lorenzo, Florence.
</item 20>

<item 21>
The Crucifixion of St Julia
The Crucifixion of St Julia is a triptych by the Dutch painter Hieronymus Bosch. Like many Bosch paintings, the date of this work was long disputed, until
dendochronologic analysis assigned it to around 1497. It is housed at the Palazzo Ducale in Venice.
</item 21>

<item 22>
Annunciation of Cortona
The Annunciation of Cortona is a panel-painting altarpiece or retable by Fra Angelico: once housed in the Church of Gesù of Cortona, it is now held at the Museo
Diocesano in Cortona.
</item 22>

<item 23>
Mosaic
Later fresco replaced the more labor-intensive technique of mosaic in Western-Europe, although mosaics were sometimes used as decoration on medieval cathedrals.
The Royal Basilica of the Hungarian kings in Székesfehérvár (Alba Regia) had a mosaic decoration in the apse. It was probably a work of Venetian or Ravennese
craftsmen, executed in the first decades of the 11th century. The mosaic was almost totally destroyed together with the basilica in the 17th century. The Golden
Gate of the St. Vitus Cathedral in Prague got its name from the golden 14th-century mosaic of the Last Judgement above the portal. It was executed by Venetian
craftsmen.
</item 23>

<item 24>
The Allegory of Faith
The Allegory of Faith, also known as Allegory of the Catholic Faith, is a painting created by Dutch artist Johannes Vermeer in about 1670–72. The painting is
currently located at the Metropolitan Museum of Art in New York, and has been since 1931.
</item 24>

<item 25>
The Worship of Venus
The Worship of Venus is an oil on canvas painting by the Italian artist Titian completed between 1518–1519, housed at the Museo del Prado in Madrid, Spain. It
describes a Roman rite of worship conducted in honour of the goddess Venus each 1 April. On this occasion, women would make offerings to representations of the
goddess so as to cleanse "every blemish on their bodies".
</item 25>

<item 26>
Art Annex
The Art Annex is a historic building on the campus of the University of New Mexico in Albuquerque, New Mexico. Built in 1926, it originally served as the
university's library. The building was designed by Trost & Trost and Elson H. Norris and features a Mayan-influenced hybrid form of Pueblo Revival architecture.
It was listed in the New Mexico State Register of Cultural Properties in 1975 and the National Register of Historic Places in 1988.
</item 26>

<item 27>
Woman with a Lute
Woman with a Lute, also known as Woman with a Lute Near a Window, is a painting created about 1662–1663 by Dutch painter Johannes Vermeer and now at the
Metropolitan Museum of Art in New York.
</item 27>

<item 28>
Canova Lions
The Canova Lions, located in front of the Corcoran Gallery of Art in Washington, D.C., are copies of a pair of lions sculpted by Antonio Canova in 1792 for the
tomb of Pope Clement XIII in St Peter's in Rome. The originals were sculpted from marble; these were cast in bronze from molds of the originals. The pieces were
installed in 1860.
</item 28>

<item 29>
Triptych of the Annunciation
Triptych of the Annunciation is a 1483 triptych by the Flemish artist known only as the Master of the Legend of Saint Ursula, located in the Indianapolis Museum
of Art, which is in Indianapolis, Indiana. It depicts the Annunciation on the central panel, while the surrounding panels and the outside of the wings are
covered in various pairs of male saints.
</item 29>

<item 30>
Venus with a Mirror
Venus with a Mirror (about 1555) is a painting by Titian, now in the National Gallery of Art in Washington, DC, and it is considered to be one of the
collection's highlights.
</item 30>

<item 31>
Scene in the Northwest: Portrait of John Henry Lefroy
Scene in the Northwest: Portrait of John Henry Lefroy, also known as The Surveyor, is a painting by Paul Kane circa 1845. It sold at auction in 2002 for C$5.1
million, making it the most expensive Canadian painting ever sold at that time. It was purchased by media magnate Ken Thomson, who donated it to the Art Gallery
of Ontario. The painting depicts British explorer John Henry Lefroy on his successful expedition to map the Magnetic North Pole.
</item 31>

<item 32>
Balbi Holy Conversation
Balbi Holy Conversation (, also known as Titian Madonna and Child with Sts Catherine and Dominic and a Donor) is an oil painting by the Italian late Renaissance
painter Titian, dated to around 1513, and now held at the Fondazione Magnani-Rocca in Traversetolo, near Parma, northern Italy.
</item 32>

<item 33>
Flora (Titian)
Flora is an oil painting by Italian late Renaissance painter Titian, dated to around 1515 and now held at the Uffizi Gallery in Florence.
</item 33>

<item 34>
Guido Maus
Guido Maus (born 5 November 1964, Malmedy) is a Belgian-born gallery owner, gallerist, curator, and long-time collector of contemporary art currently living and
working in Birmingham, Alabama.
</item 34>

<item 35>
The Last Sleep of Arthur in Avalon
The Last Sleep of Arthur in Avalon is a painting by Edward Burne-Jones, started in 1881. The massive painting measures 279 cm × 650 cm, and is widely considered
to be Burne-Jones's "magnum opus".
</item 35>

<item 36>
Last Supper (del Castagno)
The Last Supper (1445–1450) is a fresco by the Italian Renaissance artist Andrea del Castagno, located in the refectory of the convent of Sant'Apollonia, now
the "Museo di Cenacolo di Sant'Apollonia", and accessed through a door on Via Ventisette Aprile at the corner with Santa Reparata, in Florence, region of
Tuscany. The painting depicts Jesus and the Apostles during the Last Supper, with Judas, unlike all the other apostles, sitting separately on the near side of
the table, as is common in depictions of the Last Supper in Christian art.
</item 36>

<item 37>
Gagosian Gallery
Gagosian is a contemporary art gallery owned and directed by Larry Gagosian. The gallery exhibits some of the most influential artists of the 20th and 21st
centuries. There are 16 gallery spaces: five in New York; three in London; two in Paris; one each in Basel, Beverly Hills, San Francisco, Rome, Athens, Geneva
and Hong Kong.
</item 37>

<item 38>
The Feast in the House of Levi
The Feast in the House of Levi or Christ in the House of Levi is a 1573 painting by Italian painter Paolo Veronese and one of the largest canvases of the 16th
century, measuring . It is now in the Gallerie dell'Accademia in Venice. It was painted by Veronese for the rear wall of the refectory of the Basilica di Santi
Giovanni e Paolo, a Dominican friary, as a "Last Supper", to replace an earlier work by Titian destroyed in the fire of 1571.
</item 38>

<item 39>
Holy Allegory
The Holy Allegory is a painting by the Italian Renaissance master Giovanni Bellini, dating from c. 1490 to 1500. It is in the Uffizi gallery in Florence, Italy.
</item 39>

<item 40>
Psalter of Saint Louis
The Paris Psalter of St. Louis (Bibliothèque nationale de France MS Latin 10525) was made for Louis sometime between the death of his mother Blanche of Castile
in 1253 and his death in 1270. Done in the elaborate Rayonnant style and richly gilded, the manuscript contains 78 miniatures of Old Testament scenes starting
at the story of Cain and Abel and ending with the coronation of Saul, a calendar of feast days, prayers and the 150 psalms. The psalter is in excellent
condition and considered a relic of Louis IX, who was canonized in 1297.
</item 40>

<item 41>
La Schiavona
Portrait of a Lady, also known as La Schiavona (the woman from Dalmatia), is a 1510–12 portrait by Titian of an unknown woman.
</item 41>

<item 42>
Giuseppe Veneziano
Following the designers Dolce and Gabbana spotting a Veneziano painting of Christ on the cross wearing a pair of their brand name underwear briefs in the Venice
Biennale they commissioned the artist to do a portrait of them with the Madonna portrayed as the likeness of the chanteuse and performer Madonna Ciccone and the
courtiers as two putti at her feet.
</item 42>

<item 43>
Head of Christ
The Head of Christ, also called the Sallman Head, is a 1940 portrait painting of Jesus of Nazareth by American artist Warner Sallman (1892–1968). As an
extraordinarily successful work of Christian popular devotional art, it had been reproduced over half a billion times worldwide by the end of the 20th century.
Enlarged copies of the work have been made for churches, and small pocket or wallet-sized prayer cards bearing the image have been mass-produced for private
devotional use. The painting is said to have "become the basis for [the] visualization of Jesus" for "hundreds of millions" of people.
</item 43>

<item 44>
Bartolini Salimbeni Annunciation
The Bartolini Salimbeni Annunciation (Italian: "Annunciazione Bartolini Salimbeni") is a painting by the Italian Gothic painter Lorenzo Monaco, completed just
before his death (1420–1424) and housed in the Bartolini Salimbeni Chapel of the church of Santa Trinita, Florence, Italy.
</item 44>

<item 45>
Ecce Ancilla Domini
Ecce Ancilla Domini (Latin: "Behold the handmaiden of the Lord"), or The Annunciation, is an oil painting by the English artist Dante Gabriel Rossetti, first
painted in 1850 and now in Tate Britain in London. The Latin title is a quotation from the Vulgate text of the first chapter of the Gospel of Saint Luke,
describing the Annunciation, where Mary accepts the message brought to her by the Angel Gabriel that she would give birth to a child (Jesus) by God.
</item 45>

<item 46>
Allegory of Isabella d'Este's Coronation
The Allegory of Isabella d'Este's Coronation is a painting by the Italian Renaissance painter Lorenzo Costa the Elder, dating to about 1505-1506. It is
displayed in the Louvre Museum of Paris, France.
</item 46>

<item 47>
Malchiostro Annunciation
Malchiostro Annunciation is a painting by the Italian Renaissance artist Titian, completed around 1520, and housed in the Cathedral of Treviso, northern Italy.
</item 47>

<item 48>
Martelli Annunciation
The Annunciation is a painting by Fra Filippo Lippi hung in the Martelli Chapel in the left transept of the Basilica di San Lorenzo, Florence, Italy. There are
several paintings by Lippi of this same name.
</item 48>

<item 49>
Portrait of Lavinia Vecellio
Portrait of Lavinia Vecellio is a c.1545 portrait by Tiziano Vecellio (Titian) of his daughter Lavinia. This oil on wood painting is held in the Museo di
Capodimonte, Naples.
</item 49>

<item 50>
Marsuppini Coronation
The Marsuppini Coronation is a painting of the Coronation of the Virgin by the Italian Renaissance painter Filippo Lippi, dating to after 1444. It is in the
Pinacoteca Vaticana, Rome.
</item 50>
=== END ITEM id=fc440ce3bead15a1 ===

=== ITEM id=15f6692064bb69a6 ===
Gold sentences and facts:
Sentence 0: Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong District, Champasak Province, southern Laos.
  Fact 0.0: Khong Island, also called Don Khong, is the largest island in the Si Phan Don riverine archipelago.
  Fact 0.1: Khong Island is the seat of administration in the Si Phan Don riverine archipelago.
  Fact 0.2: Khong Island is located in the Mekong River.
  Fact 0.3: Khong Island is in Khong District, Champasak Province, southern Laos.
Sentence 1: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 1.0: Myanmar, also known as Burma, is the northwestern-most country of mainland Southeast Asia.
  Fact 1.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 1.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 1.3: Myanmar lies to the southeast of the Himalayas.
  Fact 1.4: The Bay of Bengal lies to the west of Myanmar.
  Fact 1.5: The Andaman Sea lies to the south of Myanmar.
  Fact 1.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 2: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 2.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 2.1: The dynasty defeated Siam in 1614.
  Fact 2.2: The dynasty restored a smaller, more manageable kingdom encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 2.3: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 2.4: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 2.5: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 2.6: The dynasty's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 2.7: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 2.8: From the 1720s onward, the kingdom was beset with a nagging rebellion in Lan Na.
  Fact 2.9: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 2.10: Hanthawaddy forces sacked Ava in 1752.
  Fact 2.11: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 3: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 3.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 3.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 3.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 3.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 3.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage.
  Fact 3.5: The Ajuran Empire's new coinage followed the Ottoman pattern.
  Fact 3.6: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.

Retrieved items:
<item 1>
Ho Chi Minh trail
Hồ Chí Minh Trail Southeastern Laos Ho Chi Minh Trail, 1967 Type Logistical system Site information Controlled by National Liberation Front Site history Built
1959 -- 1975 In use 1959 -- 1975 Battles / wars Operation Barrel Roll Operation Steel Tiger Operation Tiger Hound Operation Commando Hunt Cambodian Incursion
Operation Lam Son 719 Ho Chi Minh Campaign Operation Left Jab Operation Honorable Dragon Operation Diamond Arrow Project Copper Operation Phiboonpol Operation
Sayasila Operation Bedrock Operation Thao La Operation Black Lion Garrison information Past commanders Võ Bẩm Phan Trọng Tuệ Đồng Sỹ Nguyên Hoàng Thế Thiện
Garrison 5,000 -- 60,000
</item 1>

<item 2>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 2>

<item 3>
Na Khaulom
Na Khaulom or Ban Na Khaulom is a village in Bolikhamsai Province, in western Laos. It lies in Paksan District, to the east by road from Nong Boua and Paksan
near the border with Thailand.Na Khaulom is the eastern point of the road leading out of Paksan. At Na Khaulom the road splits north-south. The small town of
Borikham lies to the north.
</item 3>

<item 4>
Laotian diaspora
The Laotian diaspora consists of roughly 800,000 (2.5 million estimated 2018 by Seangdao Somsy LHK LLX) people, both descendants of early emigrants from Laos,
as well as more recent refugees who escaped the country following its communist takeover as a result of the Laotian Civil War. The overwhelming majority of
overseas Laotians live in just three countries: Thailand, the United States, and France.
</item 4>

<item 5>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 5>

<item 6>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 6>

<item 7>
Pakxan
Paksane, Paksan or Muang Pakxan (Lao ປາກຊັນ) () is a town in Bolikhamsai Province, in western Laos. It is the capital of Paksan District. The Nam Xan River
joins the Mekong River at Paksan on the border with Thailand, opposite Bung Kan. Paksan is well connected to the south of Laos by Route 13.
</item 7>

<item 8>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 8>

<item 9>
A Lưới District
A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau
Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area
of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for
courier flights.
</item 9>

<item 10>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 10>
=== END ITEM id=15f6692064bb69a6 ===

=== ITEM id=9e2637bac87d8308 ===
Gold sentences and facts:
Sentence 0: Pure BS is the fourth studio album by American country music artist Blake Shelton, released in 2007 on Warner Bros. Records Nashville. It produced the singles "Don't Make Me" and "The More I Drink". The album was re-released in 2008 with three bonus tracks, one of which — a cover of Michael Bublé's "Home" — was released as a single, becoming Shelton's fourth Number One country hit. Of the eleven tracks, Shelton co-wrote three. The album has been certified Gold by RIAA.
  Fact 0.0: Pure BS is the fourth studio album by American country music artist Blake Shelton.
  Fact 0.1: Pure BS was released in 2007 on Warner Bros. Records Nashville.
  Fact 0.2: Pure BS produced the singles 'Don't Make Me' and 'The More I Drink'.
  Fact 0.3: Pure BS was re-released in 2008 with three bonus tracks.
  Fact 0.4: One of the three bonus tracks on Pure BS is a cover of Michael Bublé's 'Home'.
  Fact 0.5: The cover of 'Home' was released as a single.
  Fact 0.6: The single 'Home' became Shelton's fourth Number One country hit.
  Fact 0.7: Pure BS has eleven tracks.
  Fact 0.8: Blake Shelton co-wrote three of the eleven tracks on Pure BS.
  Fact 0.9: Pure BS has been certified Gold by RIAA.
Sentence 1: Candy Coburn is an American national performing country music artist who has shared the stage with many notable artists, including Brooks and Dunn, Kellie Pickler, Montgomery Gentry, Blake Shelton, Miranda Lambert, Gary Allan, Josh Turner, Lady Antebellum and others. Scheduled to release her third album in 2010, Candy's most notable contribution to music so far has been her song, "Pink Warrior."
  Fact 1.0: Candy Coburn is an American national performing country music artist.
  Fact 1.1: Candy Coburn has shared the stage with many notable artists.
  Fact 1.2: Candy Coburn has shared the stage with Brooks and Dunn.
  Fact 1.3: Candy Coburn has shared the stage with Kellie Pickler.
  Fact 1.4: Candy Coburn has shared the stage with Montgomery Gentry.
  Fact 1.5: Candy Coburn has shared the stage with Blake Shelton.
  Fact 1.6: Candy Coburn has shared the stage with Miranda Lambert.
  Fact 1.7: Candy Coburn has shared the stage with Gary Allan.
  Fact 1.8: Candy Coburn has shared the stage with Josh Turner.
  Fact 1.9: Candy Coburn has shared the stage with Lady Antebellum and others.
  Fact 1.10: Candy Coburn is scheduled to release her third album in 2010.
  Fact 1.11: Candy Coburn's most notable contribution to music so far is her song 'Pink Warrior.'
Sentence 2: "Heart Like Mine" is a song co-written and recorded by American country music artist Miranda Lambert. It was released in January 2011 as the fifth and final single from her 2009 album "Revolution". Lambert co-wrote this song with Ashley Monroe and Travis Howard.
  Fact 2.0: 'Heart Like Mine' is a song co-written and recorded by American country music artist Miranda Lambert.
  Fact 2.1: 'Heart Like Mine' was released in January 2011.
  Fact 2.2: 'Heart Like Mine' was the fifth and final single from Miranda Lambert's 2009 album 'Revolution'.
  Fact 2.3: Miranda Lambert co-wrote 'Heart Like Mine' with Ashley Monroe.
  Fact 2.4: Miranda Lambert co-wrote 'Heart Like Mine' with Travis Howard.

Retrieved items:
<item 1>
I Belong to Me
"I Belong to Me" is a song by American recording artist Jessica Simpson from her fifth studio album, "A Public Affair". The song was written by Diane Warren and
produced by Stargate. It was released on September 26, 2006 by Epic Records, as the second single from the album. Originally the song was not included in the
standard version of the album, but was released in a version of Walmart as a bonus track. The lyrics of "I Belong to Me" is constructed in verse-chorus format
and focuses on the dissatisfaction of love.
</item 1>

<item 2>
Like a Love?
"Like a Love?" is the eighth single released by Japanese singer Ami Suzuki under label Avex Trax. It was released in July 2006.
</item 2>

<item 3>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 3>

<item 4>
Heart Like Mine
"Heart Like Mine" is a song co-written and recorded by American country music artist Miranda Lambert. It was released in January 2011 as the fifth and final
single from her 2009 album "Revolution". Lambert co-wrote this song with Ashley Monroe and Travis Howard.
</item 4>

<item 5>
My Heart (Lorrie Morgan album)
My Heart is the eighth studio album released by country music artist Lorrie Morgan. It features two chart singles: "Here I Go Again" (#72) and "Maybe Not
Tonight", a duet with Sammy Kershaw (#17). The latter song was also included on Kershaw's 1999 album "Maybe Not Tonight". The track "The Only Thing That Looks
Good on Me Is You" is a cover of a Bryan Adams song.
</item 5>

<item 6>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 6>

<item 7>
You Were Mine
"You Were Mine" is a song recorded by American country music group Dixie Chicks. It was released in December 1998 as the fourth single from the album "Wide Open
Spaces". The song hit number one on the U.S. Country singles chart, spending two weeks there in March 1999. It also placed 34th on the Billboard Hot 100 Pop
singles chart, and reached third place on Canada's country music chart.
</item 7>

<item 8>
Mama's Broken Heart
"Mama's Broken Heart" is a song recorded by American country music artist Miranda Lambert. It was released on January 14, 2013 as the fourth single from
Lambert's album, "Four the Record" (2011). "Mama's Broken Heart" was written by Brandy Clark, Shane McAnally and Kacey Musgraves, and is about a woman losing
control after a break-up and ignoring her mother's advice on dealing with such a situation.
</item 8>

<item 9>
Graph query row:
person: Miranda Lambert
relationship: RELATED_TO
detail: None
related: Mama's Broken Heart
</item 9>

<item 10>
Love Someone Like Me
"Love Someone Like Me" is a song co-written and recorded by American country music artist Holly Dunn. It was released in May 1987 as the first single from the
album "Cornerstone". The song reached #2 on the "Billboard" Hot Country Singles & Tracks chart. The song was written by Dunn and Radney Foster.
</item 10>
=== END ITEM id=9e2637bac87d8308 ===
