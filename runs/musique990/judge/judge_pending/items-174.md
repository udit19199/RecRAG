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

=== ITEM id=876c7a6797936fe5 ===
Gold sentences and facts:
Sentence 0: "Scars" is the second single from the band Papa Roach's fourth album, "Getting Away with Murder", and seventh released single in total. As with several of their other songs, Papa Roach has performed "Scars" live with Spanish lyrics.
  Fact 0.0: 'Scars' is the second single from Papa Roach's fourth album, 'Getting Away with Murder'.
  Fact 0.1: 'Scars' is the seventh released single by Papa Roach in total.
  Fact 0.2: Papa Roach has performed 'Scars' live with Spanish lyrics.
  Fact 0.3: Papa Roach has performed several of their other songs live with Spanish lyrics.
Sentence 1: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 1.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 1.1: Papa Roach was formed in 1993.
  Fact 1.2: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix.
  Fact 1.3: The original lineup of Papa Roach included guitarist Jerry Horton.
  Fact 1.4: The original lineup of Papa Roach included drummer Dave Buckner.
  Fact 1.5: The original lineup of Papa Roach included bassist Will James.
  Fact 1.6: The original lineup of Papa Roach included trombonist Ben Luther.
Sentence 2: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 2.0: The city of San Diego had a population of 1,307,402 according to the 2010 census.
  Fact 2.1: The city of San Diego covers a land area of 372.1 square miles (963.7 km2).
  Fact 2.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 2.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 2.4: The urban area of San Diego is the third-largest urban area in California, after the Los Angeles metropolitan area and the San Francisco metropolitan area.
  Fact 2.5: The Los Angeles and San Francisco metropolitan areas, along with the Riverside-San Bernardino area, form metropolitan areas in California larger than the San Diego metropolitan area.
  Fact 2.6: Those larger California metropolitan areas had a total population of 3,095,313 at the 2010 census.
Sentence 3: Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation). The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death metal label.
  Fact 3.0: Pathology is an American death metal band from San Diego, California.
  Fact 3.1: Pathology was formed in 2006 by drummer Dave Astor.
  Fact 3.2: Dave Astor was previously with The Locust.
  Fact 3.3: Dave Astor was previously with Cattle Decapitation.
  Fact 3.4: Pathology was signed to Victory Records for an over three-year period.
  Fact 3.5: Pathology is now signed to Sevared Records.
  Fact 3.6: Sevared Records is an independent New York-based death metal label.

Retrieved items:
<item 1>
Scars (Papa Roach song)
"Scars" is the second single from the band Papa Roach's fourth album, "Getting Away with Murder", and seventh released single in total. As with several of their
other songs, Papa Roach has performed "Scars" live with Spanish lyrics.
</item 1>

<item 2>
Infest (album)
Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and
became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping
and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a
Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to
date.
</item 2>

<item 3>
Pathology (band)
Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation).
The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death
metal label.
</item 3>

<item 4>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 4>

<item 5>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 5>

<item 6>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 6>

<item 7>
Papa Roach
Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry
Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
</item 7>

<item 8>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 8>

<item 9>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 9>

<item 10>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 10>
=== END ITEM id=876c7a6797936fe5 ===

=== ITEM id=a584c20a1d3dab4b ===
Gold sentences and facts:
Sentence 0: The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
  Fact 0.0: Marchese Camillo Serafini held the post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano).
  Fact 0.1: Marchese Camillo Serafini held the post of Governor of Vatican City from the foundation of the state in 1929.
  Fact 0.2: Marchese Camillo Serafini held the post of Governor of Vatican City until his death in 1952.
  Fact 0.3: No successor was appointed to the post of Governor of Vatican City.
  Fact 0.4: The post of Governor of Vatican City was not mentioned in the Fundamental Law of Vatican City State.
  Fact 0.5: The Fundamental Law of Vatican City State was issued by Pope John Paul II on 26 November 2000.
  Fact 0.6: The Fundamental Law of Vatican City State entered into force on 22 February 2001.
Sentence 1: The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
  Fact 1.0: The Papal Basilica of St. Peter in the Vatican is also called simply St. Peter's Basilica.
  Fact 1.1: The Papal Basilica of St. Peter in the Vatican is Italian: Basilica Papale di San Pietro in Vaticano.
  Fact 1.2: St. Peter's Basilica is Latin: Basilica Sancti Petri.
  Fact 1.3: St. Peter's Basilica is an Italian Renaissance church.
  Fact 1.4: St. Peter's Basilica is in Vatican City.
  Fact 1.5: Vatican City is the papal enclave within the city of Rome.
Sentence 2: Đakovo Cathedral is the biggest sacral newly built building of Croatian historicism. The St. Peter Cathedral in Đakovo is the town's most famous landmark and the most important sacral object.
  Fact 2.0: Đakovo Cathedral is the biggest sacral newly built building of Croatian historicism.
  Fact 2.1: The St. Peter Cathedral in Đakovo is the town's most famous landmark.
  Fact 2.2: The St. Peter Cathedral in Đakovo is the most important sacral object in the town.

Retrieved items:
<item 1>
Đakovo Cathedral
The Đakovo Cathedral or Cathedral basilica of St. Peter () is the cathedral of the Roman Catholic Archdiocese of Đakovo-Osijek in Đakovo, Croatia.
</item 1>

<item 2>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 2>

<item 3>
Đakovo Cathedral
Đakovo Cathedral is the biggest sacral newly built building of Croatian historicism. The St. Peter Cathedral in Đakovo is the town's most famous landmark and
the most important sacral object.
</item 3>

<item 4>
Dedication of Saints Peter and Paul
The Dedication of the Basilicas of the Apostles Peter and Paul is a feast day on the liturgical calendar of the Catholic Church, which is celebrated on 18
November.
</item 4>

<item 5>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 5>

<item 6>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 6>

<item 7>
Stracimir Zavidović
In 1166 Stefan Nemanja overthrew Tihomir in a coup and had him and his brothers, Stracimir and Miroslav, expelled to Byzantium in 1167/1168. Stefan Nemanja
defeated Tihomir and his Byzantine army. Tihomir drowned in a river and the other brothers were stripped of their titles, with Nemanja becoming ruler of All
Serbia. He pardoned his brothers and Stracimir continued to rule his lands. When Stefan Nemanja besieged and retook control of Duklja in the 1180s, Stracimir
and Miroslav attacked the forces of Doclean ruler and kinsman Mihailo.
</item 7>

<item 8>
Banja Monastery
Banja Monastery () is a Serbian Orthodox Monastery located near Priboj, Serbia. Monastery Banja presents Cultural Monument of Exceptional Importance in Serbia.
</item 8>

<item 9>
Saint Sava
He is widely considered as one of the most important figures of Serbian history. Saint Sava is venerated by the Serbian Orthodox Church as its founder on . Many
artistic works from the Middle Ages to modern times have interpreted his career. He is the patron saint of Serbia, Serbs, and Serbian education. The Church of
Saint Sava in Belgrade is dedicated to him, built where the Ottomans burnt his remains in 1594 during an uprising in which the Serbs used icons of Sava as their
war flags; the church is one of the largest church buildings in the world.
</item 9>

<item 10>
Josip Broz Tito
Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 –
the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern
Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a
massive celebration.
</item 10>
=== END ITEM id=a584c20a1d3dab4b ===
