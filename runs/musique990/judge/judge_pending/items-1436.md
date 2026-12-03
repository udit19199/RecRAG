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

=== ITEM id=908d69c4741374ef ===
Gold sentences and facts:
Sentence 0: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 0.0: "Dunn Dunn" was produced by Born Immaculate and DJ Pooh.
  Fact 0.1: "Dunn Dunn" is the second single from Shawty Lo's debut solo album, "Units in the City".
  Fact 0.2: Part of Shawty Lo's third single, "Foolish," is played at the end of the video.
  Fact 0.3: At the end of the video, "to be continued" is seen on the screen.
Sentence 1: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 1.0: Jeremy F. Gilmer feared that Atlanta would become the target of a major Union invasion.
  Fact 1.1: In 1864, Atlanta became the target of a major Union invasion.
  Fact 1.2: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 1.3: The battles included the Battle of Peachtree Creek.
  Fact 1.4: The battles included the Battle of Atlanta.
  Fact 1.5: The battles included the Battle of Ezra Church.
  Fact 1.6: The battles included the Battle of Jonesboro.
  Fact 1.7: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 1.8: Hood's evacuation of Atlanta followed a five-week siege mounted by Union Gen. William Sherman.
  Fact 1.9: On September 1, 1864, Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 2: The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks declined over a decade.
  Fact 2.0: In 2010, the city's population was 44% white.
  Fact 2.1: In 2010, the city's population was 33.3% non-Hispanic white.
  Fact 2.2: In 2010, the city's population was 25.5% black.
  Fact 2.3: In 2010, the city's population was 23% non-Hispanic black.
  Fact 2.4: In 2010, 0.7% of the city's population was Native American.
  Fact 2.5: In 2010, 12.7% of the city's population was Asian.
  Fact 2.6: Hispanics of any race represented 28.6% of the city's population in 2010.
  Fact 2.7: Asians were the fastest-growing segment of the city's population between 2000 and 2010.
  Fact 2.8: The non-Hispanic white population declined 3 percent.
  Fact 2.9: The non-Hispanic white decline was the smallest recorded decline in decades.
  Fact 2.10: For the first time since the Civil War, the number of blacks declined over a decade.
  Fact 2.11: The number of blacks declined over a decade for the first time since the Civil War.
Sentence 3: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 3.0: The discography is of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia.
  Fact 3.1: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 3.2: The discography of Shawty Lo consists of one studio album.
  Fact 3.3: The discography of Shawty Lo consists of one posthumous album.
  Fact 3.4: The discography of Shawty Lo consists of 15 mixtapes.
  Fact 3.5: The discography of Shawty Lo consists of 20 singles.
  Fact 3.6: The 20 singles include 12 as a featured artist.

Retrieved items:
<item 1>
New York City
At the end of the Second Anglo-Dutch War, the English gained New Amsterdam (New York) in North America in exchange for Dutch control of Run, an Indonesian
island. Several intertribal wars among the Native Americans and some epidemics brought on by contact with the Europeans caused sizable population losses for the
Lenape between the years 1660 and 1670. By 1700, the Lenape population had diminished to 200.
</item 1>

<item 2>
New York (state)
Both the Dutch and the British imported African slaves as laborers to the city and colony; New York had the second - highest population of slaves after
Charleston, South Carolina. Slavery was extensive in New York City and some agricultural areas. The state passed a law for the gradual abolition of slavery soon
after the Revolutionary War, but the last slave in New York was not freed until 1827.
</item 2>

<item 3>
Dunbar Hospital
The Dunbar Hospital was the first hospital for the black community in Detroit, Michigan. It is located at 580 Frederick Street, and is currently the
administrative headquarters of the Detroit Medical Society. It was listed on the National Register of Historic Places in 1979.
</item 3>

<item 4>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 4>

<item 5>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 5>

<item 6>
South Bronx
The phrase ``The Bronx is burning, ''attributed to Howard Cosell during Game 2 of the 1977 World Series featuring the New York Yankees and Los Angeles Dodgers,
refers to the arson epidemic caused by the total economic collapse of the South Bronx during the 1970s. During the game, as ABC switched to a generic helicopter
shot of the exterior of Yankee Stadium, an uncontrolled fire could clearly be seen burning in the ravaged South Bronx surrounding the park, leading Cosell to
intone,`` There it is, ladies and gentlemen, the Bronx is burning.''
</item 6>

<item 7>
The Bronx
Starting in the 1970s, the Bronx often symbolized violence, decay, and urban ruin. The wave of arson in the South Bronx in the 1960s and 1970s inspired the
observation that "The Bronx is burning": in 1974 it was the title of both a New York Times editorial and a BBC documentary film. The line entered the
pop-consciousness with Game Two of the 1977 World Series, when a fire broke out near Yankee Stadium as the team was playing the Los Angeles Dodgers. Numerous
fires had previously broken out in the Bronx prior to this fire. As the fire was captured on live television, announcer Howard Cosell is wrongly remembered to
have said something like, "There it is, ladies and gentlemen: the Bronx is burning". Historians of New York City frequently point to Cosell's remark as an
acknowledgement of both the city and the borough's decline. A new feature-length documentary film by Edwin Pagan called Bronx Burning is in production in 2006,
chronicling what led up to the numerous arson-for-insurance fraud fires of the 1970s in the borough.
</item 7>

<item 8>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 8>

<item 9>
Black people
By that time, the majority of black people in the United States were native-born, so the use of the term "African" became problematic. Though initially a source
of pride, many blacks feared that the use of African as an identity would be a hindrance to their fight for full citizenship in the US. They also felt that it
would give ammunition to those who were advocating repatriating black people back to Africa. In 1835, black leaders called upon Black Americans to remove the
title of "African" from their institutions and replace it with "Negro" or "Colored American". A few institutions chose to keep their historic names, such as the
African Methodist Episcopal Church. African Americans popularly used the terms "Negro" or "colored" for themselves until the late 1960s.
</item 9>

<item 10>
New York City
New York grew in importance as a trading port while under British rule in the early 1700s. It also became a center of slavery, with 42% of households holding
slaves by 1730, more than any other city other than Charleston, South Carolina. Most slaveholders held a few or several domestic slaves, but others hired them
out to work at labor. Slavery became integrally tied to New York's economy through the labor of slaves throughout the port, and the banks and shipping tied to
the South. Discovery of the African Burying Ground in the 1990s, during construction of a new federal courthouse near Foley Square, revealed that tens of
thousands of Africans had been buried in the area in the colonial years.
</item 10>
=== END ITEM id=908d69c4741374ef ===

=== ITEM id=a1624034dc9a8e65 ===
Gold sentences and facts:
Sentence 0: Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones. It was recorded at Studio 606 in Los Angeles, with the Grammy Award winning record producer Nick Raskulinecz.
  Fact 0.0: Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones.
  Fact 0.1: Never Too Loud was recorded at Studio 606 in Los Angeles.
  Fact 0.2: Never Too Loud was recorded with Grammy Award winning record producer Nick Raskulinecz.
Sentence 1: Danko Jones is a Canadian rock trio from Toronto, Ontario. The band consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox (drums). The band's rock music includes elements of punk and they are known for their humorous lyrics and energetic live shows.
  Fact 1.0: Danko Jones is a Canadian rock trio from Toronto, Ontario.
  Fact 1.1: The band Danko Jones consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox (drums).
  Fact 1.2: The band's rock music includes elements of punk.
  Fact 1.3: The band Danko Jones is known for its humorous lyrics.
  Fact 1.4: The band Danko Jones is known for its energetic live shows.
Sentence 2: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 2.0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 2.1: Casa Loma is now a historic house museum and landmark.
  Fact 2.2: Casa Loma was constructed from 1911 to 1914.
  Fact 2.3: Casa Loma was constructed as a residence for financier Sir Henry Pellatt.
  Fact 2.4: The architect of Casa Loma was E. J. Lennox.
  Fact 2.5: E. J. Lennox designed several other city landmarks.
  Fact 2.6: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.

Retrieved items:
<item 1>
Vyshnivets Palace
The Vyshnivets Palace () or the Wiśniowiecki Palace () is located in the urban-type settlement of Vyshnivets (near the city of Zbarazh) in Ternopil Oblast of
western Ukraine. Historically, it was the main seat of the Wiśniowiecki princely family which takes its name from this castle.
</item 1>

<item 2>
Don't Stop Me Now
``Do n't Stop Me Now ''is a song by the British rock band Queen, featured on their 1978 album Jazz that was released as a single in 1979. Written by lead singer
Freddie Mercury, it was recorded in August 1978 at Super Bear Studios in Berre - les - Alpes (Alpes - Maritimes), France, and is the twelfth track on the album.
</item 2>

<item 3>
Casa Loma
Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum
and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other
city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
</item 3>

<item 4>
Château de Chalmazel
The Château de Chalmazel, or Château des Talaru is a castle situated in the "commune" of Chalmazel, in the Loire "département" of France. It is located in the
Haut-Forez, between the towns of Saint-Étienne and Thiers. Its name in medieval times was "Saint-Jehan-des-Neiges". The castle dominates the valley of the
Lignon and it was built to be an impregnable fortress on the instructions of the Count of Forez.
</item 4>

<item 5>
Canova Lions
The Canova Lions, located in front of the Corcoran Gallery of Art in Washington, D.C., are copies of a pair of lions sculpted by Antonio Canova in 1792 for the
tomb of Pope Clement XIII in St Peter's in Rome. The originals were sculpted from marble; these were cast in bronze from molds of the originals. The pieces were
installed in 1860.
</item 5>

<item 6>
Golden Nugget Atlantic City
Golden Nugget Atlantic City Location Atlantic City, New Jersey Address 1 Castle Boulevard Opening date June 19, 1985; 32 years ago (June 19, 1985) Theme Gold
Rush No. of rooms 728 Total gaming space 74,252 sq ft (6,898.2 m) Signature attractions Farley State Marina The Deck Notable restaurants Chart House Lillie's
Asian Cuisine Vic & Anthony's Casino type Land Owner Landry's, Inc. Previous names Trump's Castle Trump Marina Renovated in 1997, 2006, 2011 Website
www.goldennugget.com/atlantic city
</item 6>

<item 7>
Krimulda Castle
The Krimulda Castle () is located just outside Sigulda, Sigulda municipality, Latvia and is a tourist attraction. The castle dates from the 14th century and was
destroyed in a war in 1601.
</item 7>

<item 8>
Sky Mirror
Sky Mirror is a public sculpture by artist Anish Kapoor. Commissioned by the Nottingham Playhouse, it is installed outside the theatre in Wellington Circus,
Nottingham, England. "Sky Mirror" is a -wide concave dish of polished stainless steel weighing and angled up towards the sky. Its surface reflects the
ever-changing environment.
</item 8>

<item 9>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 9>

<item 10>
Buckingham Palace
At the centre of this wing is the famous balcony with the Centre Room behind its glass doors. This is a Chinese-style saloon enhanced by Queen Mary, who,
working with the designer Sir Charles Allom, created a more "binding" Chinese theme in the late 1920s, although the lacquer doors were brought from Brighton in
1873. Running the length of the piano nobile of the east wing is the great gallery, modestly known as the Principal Corridor, which runs the length of the
eastern side of the quadrangle. It has mirrored doors, and mirrored cross walls reflecting porcelain pagodas and other oriental furniture from Brighton. The
Chinese Luncheon Room and Yellow Drawing Room are situated at each end of this gallery, with the Centre Room obviously placed in the centre.
</item 10>

<item 11>
Of Montreal
of Montreal is an American indie pop band from Athens, Georgia. It was founded by frontman Kevin Barnes in 1996, named after a failed romance between Barnes and
a woman "of Montreal." The band is identified as part of the Elephant 6 collective. Throughout its existence, of Montreal's musical style has evolved
considerably and drawn inspiration from 1960s psychedelic pop acts.
</item 11>

<item 12>
Bluebeard's Castle
Bluebeard's Castle (; literally: "The Blue-Bearded Duke's Castle") is a one-act expressionist opera by Hungarian composer Béla Bartók. The libretto was written
by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by Charles Perrault. The
opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard (), and his new wife Judith (); the two have just eloped and
Judith is coming home to Bluebeard's castle for the first time.
</item 12>

<item 13>
Westminster Choir College
Westminster Choir College is a residential conservatory of music located in Princeton, New Jersey, United States. Westminster Choir College educates students at
the undergraduate and graduate levels for musical careers in music education, voice performance, piano performance, organ performance, pedagogy, music theory
and composition, conducting, sacred music, and arts management; professional training in musical skills with an emphasis on performance is complemented by
studies in the liberal arts. All students study with Westminster's voice faculty, the largest voice faculty in the world. The school's proximity to New York
City and Philadelphia provides students with easy access to the musical resources of both cities.
</item 13>

<item 14>
Paris
In the late 12th-century, a school of polyphony was established at the Notre-Dame. A group of Parisian aristocrats, known as Trouvères, became known for their
poetry and songs. Troubadors were also popular. During the reign of Francois I, the lute became popular in the French court, and a national musical printing
house was established. During the Renaissance era, the French Boleroroyals "disported themselves in masques, ballets, allegorical dances, recitals, and opera
and comedy". Baroque-era composers include Jean-Baptiste Lully, Jean-Philippe Rameau, and François Couperin and were popular. The Conservatoire de Musique de
Paris was founded in 1795. By 1870, Paris had become an important centre for symphony, ballet and operatic music.
</item 14>

<item 15>
Tenement (band)
Tenement is a three piece rock band from Appleton, Wisconsin formed in 2006. They are often associated with the American hardcore punk scene. Their recorded
output has been described as everything from "noise pop" to "fuzz punk", while in a live setting they are often known for experimentation, improvisation, and
high-energy performance. The visual art of singer/guitarist Amos Pitsch is associated with most of their records, as well as several records by other notable
punk and hardcore bands. In 2016, they were included in "Rolling Stone's" "10 Great Modern Punk Bands".
</item 15>

<item 16>
Cardillac
Cardillac is an opera by Paul Hindemith in three acts and four scenes. Ferdinand Lion wrote the libretto based on characters from the short story "Das Fräulein
von Scuderi" by E.T.A. Hoffmann.
</item 16>

<item 17>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 17>

<item 18>
The Phantom of the Opera
In Paris in the 1880s, the Palais Garnier opera house is believed to be haunted by an entity known as the Phantom of the Opera, or simply the Opera Ghost. A
stagehand named Joseph Buquet is found hanged and the rope around his neck goes missing. At a gala performance for the retirement of the opera house's two
managers, a young little - known Swedish soprano, Christine Daaé, is called upon to sing in the place of the Opera's leading soprano, Carlotta, who is ill, and
her performance is an astonishing success. The Vicomte Raoul de Chagny, who was present at the performance, recognizes her as his childhood playmate and recalls
his love for her. He attempts to visit her backstage, where he hears a man complimenting her from inside her dressing room. He investigates the room once
Christine leaves, only to find it empty.
</item 18>

<item 19>
Van Cleve Opera House
The Van Cleve Opera House was an opera house located in Hartford City, Indiana in the United States. It opened in 1882. As of 1884 it was claimed to be able to
seat 700 people, but in 1902 it was seating 450 patrons. The opera house featured minstrel works, including around 1902, when "Mr. Mikado" by Frank Dumont was
performed. The opera house also hosted academic lectures.
</item 19>

<item 20>
Voices of Wonder
Voices of Wonder aka Voice of Wonder Records was one of the most important rock record labels in Oslo, Norway in the early 1990s. The label was fronted by a
small and intimate record store on Olaf Ryes plass, which in addition to the labels own artists specialized in the English Earache Records and the American Sub
Pop labels.
</item 20>

<item 21>
Edelweiss (song)
A performance by Jeanette Olsson is used as the opening sequence music for the Amazon Original Series The Man in the High Castle.
</item 21>

<item 22>
Castle Rock (TV series)
Castle Rock is an upcoming American psychological horror web television series based on the stories of Stephen King, intertwining characters and themes from the
fictional town of Castle Rock. It is set to premiere in mid-2018 on Hulu.
</item 22>

<item 23>
Streetlight Manifesto
Streetlight Manifesto is an American Ska punk band from New Brunswick, New Jersey formed in 2002. They released their first album, "Everything Goes Numb", which
was distributed by Victory Records, on August 26, 2003. The band headlined and sold out their first concert at Rutgers University in New Brunswick, New Jersey
on December 9, 2003. Several of Streetlight Manifesto's members were well known in the New Jersey third wave ska community for their roles in past ska punk
bands from that area, primarily Kalnoky's Catch 22 and fellow New Jersey band One Cool Guy.
</item 23>

<item 24>
You'll Never Walk Alone
The song is also sung at association football clubs around the world, where it is performed by a massed chorus of supporters on matchday; this tradition began
at Liverpool F.C. after the chart success of the 1963 single of the song by the local Liverpool group Gerry and the Pacemakers.
</item 24>

<item 25>
Westminster Abbey
The chapter house was built concurrently with the east parts of the abbey under Henry III, between about 1245 and 1253. It was restored by Sir George Gilbert
Scott in 1872. The entrance is approached from the east cloister walk and includes a double doorway with a large tympanum above.
</item 25>

<item 26>
Unexploded
Unexploded is the name of a one-man rock band as well as the alias of its singer-songwriter member. Founded in 2002, Unexploded was asked to perform at several
festivals in 2004, but settled for releases on 2 compilations; one in Japan on Stargate Recordings Antenna Volume One in company with amongst others Bill
Laswell.
</item 26>

<item 27>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 27>

<item 28>
Sons of the Never Wrong
The Sons of the Never Wrong is a Chicago-based singer/songwriter folk music trio founded in 1992. Current band members are Bruce Roper, Deborah Lader (since
1998), and Sue Demel.
</item 28>

<item 29>
The X Factor (British series 7)
For their qualifying song, and their first as a group, at judges' houses, One Direction sang an acoustic version of ``Torn ''. In week 1 of the live shows, they
performed`` Viva la Vida'' and were safe for the week. Week 2 was ``Musical Heroes ''and One Direction sang`` My Life Would Suck Without You'', which received
positive comments from the judges; Minogue called them ``five heartthrobs ''and praised their performance, Cole called them`` cute'', and Cowell said ``You are
the most exciting pop band in the country right now. ''They sang`` Nobody Knows'' in week 3 and ``Total Eclipse of the Heart ''in week 4. In week 4, girl band
Belle Amie were eliminated, leaving One Direction as Cowell's last remaining act. They sang`` Kids in America'' in week 5, ``Something About the Way You Look
Tonight ''in week 6, and`` All You Need Is Love'' in week 7. They were safe each week, never once being in the bottom two.
</item 29>

<item 30>
Celesta
The celesta has been common in cinema for decades. In addition to supplementing numerous soundtrack orchestrations for films of the 1930s, 1940s and 1950s, the
celesta has occasionally been spotlighted to invoke a whimsical air. For example, in Pinocchio (1940), a small motif on the celesta is used whenever the Blue
Fairy appears out of thin air or performs magic. Celesta also provides the signature opening of Pure Imagination, a song (sung by Gene Wilder) from the 1971
film Willy Wonka & the Chocolate Factory. Composer John Williams's scores for the first three Harry Potter films feature the instrument, particularly in the
first two films' frequent statements of ``Hedwig's Theme ''.
</item 30>

<item 31>
Pete Townshend Live BAM 1993
Pete Townshend Live BAM 1993 is a live recording by Pete Townshend. The music was recorded at the Brooklyn Academy of Music, Brooklyn, N.Y., on 7 August 1993
and a double CD released 11 August 2003 by UK company Eel Pie Recording Productions Ltd. The concert took place during Townshend's "Psychoderelict" tour and the
CD features the entire "Psychoderlict" performance as well as selections from Townshend's catalogue.
</item 31>

<item 32>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 32>

<item 33>
The Philadelphia Brass
The Philadelphia Brass is a touring professional brass quintet based in Philadelphia, Pennsylvania. Noted and acclaimed for its members' excellent musicianship
and humorous dispositions, The Philadelphia Brass has performed in over 500 concerts, toured internationally as well as throughout the United States of America,
and given numerous clinics and master classes. In addition to its status as a performing ensemble, The Philadelphia Brass is committed to public education; the
group has coached musicians of all ages, and each member is a noted music educator.
</item 33>

<item 34>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 34>

<item 35>
Liliana Mumy
Her father is actor Bill Mumy. Among his many roles, her father appeared as a child in the 1961 The Twilight Zone episode ``It's a Good Life '', and Liliana
appeared with her father, as his child, in the revival series' 2003 sequel episode`` It's Still a Good Life''. She currently voices Beth Tezuka, in the animated
web series Bravest Warriors and Leni Loud in the Nickelodeon TV series The Loud House, and has been joined by her father on some episodes of both shows.
</item 35>

<item 36>
The Sound of Music
The Sound of Music opened on Broadway at the Lunt - Fontanne Theatre on November 16, 1959, moved to the Mark Hellinger Theatre on November 6, 1962, and closed
on June 15, 1963, after 1,443 performances. The director was Vincent J. Donehue, and the choreographer was Joe Layton. The original cast included Mary Martin
(at age 46) as Maria, Theodore Bikel as Captain Georg von Trapp, Patricia Neway as Mother Abbess, Kurt Kasznar as Max Detweiler, Marion Marlowe as Elsa
Schräder, Brian Davies as Rolf and Lauri Peters as Liesl. Sopranos Patricia Brooks and June Card were ensemble members in the original production. The show tied
for the Tony Award for Best Musical with Fiorello!. Other awards included Martin for Best Actress in a Musical, Neway for Best Featured Actress, Best Scenic
Design (Oliver Smith) and Best Conductor And Musical Director (Frederick Dvonch). Bikel and Kasznar were nominated for acting awards, and Donehue was nominated
for his direction.
</item 36>

<item 37>
The Loud House
Lynn Loud, Sr. (voiced by Brian Stepanek) -- He is the father of the Loud children. His whole face is unseen until ``11 Louds a Leapin '. ''Lynn Sr. often
breaks up fights between his children before it goes too far. In addition, Lynn Sr. does all the cooking in the family as he dreams of being a chef and open his
own restaurant someday. In`` Along Came a Sister'', it is revealed that he has a fear of spiders like Leni. In ``Anti-Social, ''it is revealed that he has a
band called the Clang with Kotaro.
</item 37>

<item 38>
Defunkt
Defunkt is a musical group founded by trombonist/singer Joseph Bowie 1978 in New York City, United States, and still active. Their music touches on elements of
punk rock, funk and jazz.
</item 38>

<item 39>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 39>

<item 40>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 40>

<item 41>
Lockroy
Born in Turin as the son of Baron General Henri Simon, who forbade his son's use of his surname in an artistic career, Joseph-Philippe Simon began as an actor
under the pseudonym Lockroy at the Odéon-Théâtre de l'Europe and the Comédie-Française in Paris before devoting himself entirely to writing. For a few months in
1848 he served as provisional administrator of the Comédie-Française.
</item 41>

<item 42>
Queen (band)
On 20 September 2013, Queen + Adam Lambert performed at the iHeartRadio Music Festival at the MGM Grand Hotel & Casino in Las Vegas. On 6 March 2014, the band
announced on Good Morning America that Queen + Adam Lambert will tour North America in Summer 2014. The band will also tour Australia and New Zealand in
August/September 2014. In an interview with Rolling Stone, May and Taylor said that although the tour with Lambert is a limited thing, they are open to him
becoming an official member, and cutting new material with him.
</item 42>

<item 43>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 43>

<item 44>
Ivor Cutler
In 2014 a new play, "The Beautiful Cosmos of Ivor Cutler", a co-production by Vanishing Point and National Theatre of Scotland, was performed.
</item 44>

<item 45>
Katzenstein Castle
Katzenstein Castle is one of the oldest remaining Hohenstaufen castles in Germany. It is located in a borough that shares its name with the castle in the
Dischingen municipality of the Heidenheim district of Baden-Württemberg. The castle is open to visitors and contains several dining rooms as well as hotel
rooms.
</item 45>

<item 46>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 46>

<item 47>
Volksbühne
The Volksbühne was built during the years 1913 to 1914 and was designed by Oskar Kaufmann, with integrated sculpture by Franz Metzner. It opened on December 30,
1914 and has its origin in an organization known as the "Freie Volksbühne" ("Free People's Theater") founded in 1890 by Bruno Wille and Wilhelm Bölsche, which
sketched out the vision for a theater "of the people" in 1892. The goal of the organization was to promote the naturalist plays of the day at prices accessible
to the common worker. The original slogan inscribed on the edifice was "Die Kunst dem Volke" ("Art to the people"). During World War II, the theatre was heavily
damaged like much of the rest of Berlin. From 1950 to 1954, it was rebuilt according to the design of architect Hans Richter.
</item 47>

<item 48>
Things I Know to Be True
Things I Know To Be True is a theatre production produced by State Theatre Company South Australia and Frantic Assembly, directed by Geordie Brookman and Scott
Graham. It was written by Andrew Bovell and features the music of Nils Frahm. The play is naturalistic but features a great use of non-naturalistic physical
movement to emphasise the emotional connection between the characters - following the story of the Price Family and their problems. The play is set in Adelaide,
Australia, which is where the play held its World Premiere in May 2016. It subsequently toured the United Kingdom twice.
</item 48>

<item 49>
Perfect Night: Live in London
Perfect Night: Live in London is an acoustic live album by Lou Reed recorded during the Meltdown '97 festival. It includes a version of the Velvet Underground's
"I'll Be Your Mirror", originally sung by Nico. The album includes two songs, "Talking Book" and "Into The Divine" from the 1996 play "Time Rocker" Lou's
collaboration with Robert Wilson (direction and design), and Darryl Pinckney (text). The cover photograph was taken by Timothy Greenfield-Sanders. In Australia,
the 2-CD tour edition of Reed's album "Ecstasy" included "Perfect Night" as the second disc.
</item 49>

<item 50>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 50>

<item 51>
The Little Orchestra Society
The Little Orchestra Society is an American orchestra based at 330 West 42nd Street, 12th Floor, in New York City. It was founded in 1947 by Thomas Scherman,
who served as its conductor until his death in 1979. From 1979 to 2011 the Orchestra was led by Dino Anagnost. Its membership has ranged between 45 and 60
musicians. The orchestra's name is borrowed from The Little Orchestra of London, which was formed by Felix Mendelssohn during the Bach Revival. In 2013, the
Orchestra named James Judd its new Music Director.
</item 51>

<item 52>
Clashmore
Clashmore (Irish "Clais Mhór") is a village in west County Waterford, Ireland. The village and surrounding district are very low lying, as the name Clais Mór
--- "The great hollow or trench" --- implies; elsewhere the land is rather hilly. It is also a parish in the Roman Catholic Diocese of Waterford and Lismore.
</item 52>

<item 53>
Lateduster
Lateduster is an American instrumental music group from Minneapolis, Minnesota. It was most active between 1999 and 2003, with reunion shows in 2005 and 2011.
The band's core members were Andrew Broder, Martin Dosh, JG Everest and Bryan Olson.
</item 53>

<item 54>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 54>

<item 55>
Winhill/Losehill
Winhill/Losehill is a Swedish six-member musical band from Umeå, Sweden led by vocalist Jonas Svennem Lundberg. The band's name is taken from two mountains
located in the English village of Hope, Derbyshire, namely Win Hill and Lose Hill. It is a tribute to the location where Jonas Svennem Lundberg took part in a
folk music camp at a younger age.
</item 55>

<item 56>
Small Factory
Small Factory was an American indie rock band formed in 1991 and based in Providence, R.I.. The group was well regarded as an exemplar of 1990s indie rock
although they never achieved great success or influence. The band broke up in 1995, and Dave Auchenbach formed Flora Street, while the other two members
continued working together as The Godrays. Phoebe Summersquash later voiced a character on the TV series Downtown, and in 2005 appeared in Sarah Silverman's
film "Jesus Is Magic." Alex Kemp moved to Chicago and formed the band Assassins with Joe Cassidy, Aaron Miller, Merritt Lear and David Golitko. After signing
with the major label Arista, the album was subsequently never released as the label's president L.A. Reid was fired and the holding company, BMG, briefly closed
the company.
</item 56>

<item 57>
Valencia
World-renowned (and city-born) architect Santiago Calatrava produced the futuristic City of Arts and Sciences (Ciutat de les Arts i les Ciències), which
contains an opera house/performing arts centre, a science museum, an IMAX cinema/planetarium, an oceanographic park and other structures such as a long covered
walkway and restaurants. Calatrava is also responsible for the bridge named after him in the centre of the city. The Music Palace (Palau De La Música) is
another noteworthy example of modern architecture in Valencia.
</item 57>

<item 58>
Landesmuseum Württemberg
The museum's main location is the Old Castle in Stuttgart. The nearby granary and the cellar of the New Castle also contain parts of the collections as well as
Waldenbuch Castle outside of Stuttgart.
</item 58>

<item 59>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 59>

<item 60>
Nasum
Nasum (pronounced 'nah-zumm') was a grindcore band from Örebro, Sweden formed in 1992. The band released four studio albums, developed into "one of that
country's premier metal acts" and disbanded after the December 2004 tsunami killed the band's frontman, Mieszko Talarczyk. The band's name, Latin for "nose",
was taken from the horror film "Flesh for Frankenstein."
</item 60>

<item 61>
Lucy Fallon
Lucy Fallon Lucy Elizabeth Fallon (1995 - 11 - 13) 13 November 1995 (age 22) Blackpool, Lancashire, England Occupation Actress Years active 2015 -- present
Known for Coronation Street (2015 --) Home town Cleveleys, Lancashire, England
</item 61>

<item 62>
Iron Maiden
Iron Maiden were formed on Christmas Day in 1975 by bassist Steve Harris shortly after he left his previous group, Smiler. Harris attributes the band's name to
a film adaptation of The Man in the Iron Mask from the novel by Alexandre Dumas, the title of which reminded him of the iron maiden torture device. After months
of rehearsal, Iron Maiden made their debut at St. Nicks Hall in Poplar on 1 May 1976, before taking up a semi-residency at the Cart and Horses Pub in Maryland
Point, Stratford.
</item 62>

<item 63>
Fischerspooner
Fischerspooner is an electroclash duo and performance troupe formed in 1998 in New York City. The name is a combination of the founders' last names, Warren
Fischer and Casey Spooner.
</item 63>

<item 64>
New Castle Northwest, Pennsylvania
New Castle Northwest is a census-designated place (CDP) in Lawrence County, Pennsylvania, United States. The population was 1,413 at the 2010 census.
</item 64>

<item 65>
Great Wolf Resorts
Black Wolf Lodge was founded in 1997 by brothers Jack and Andrew ``Turk ''Waterman, the original owners of Noah's Ark water park in Wisconsin Dells, Wisconsin.
Black Wolf Lodge was purchased by The Great Lakes Company in 1999. Later that year, founders Marc Vaccaro and Bruce Neviaser changed the name to Great Wolf
Lodge and the company headquarters were established in Madison, Wisconsin. In 2001, the company built a second location in Sandusky, Ohio, and named it Great
Bear Lodge. When a third location opened in 2003, the decision was made to place all future parks under the Great Wolf Lodge banner. The name of the Ohio
location was changed to Great Wolf Lodge in 2004. The chain has since added twelve additional locations and has one in development.
</item 65>

<item 66>
Juventas New Music Ensemble
The Juventas New Music Ensemble is an instrumental ensemble located in Boston, Massachusetts devoted to performing musical works by composers under the age of
35. Their programming focuses on composers who actively blur the boundaries between popular musical genres and traditional art music. Since its inception,
Juventas has received favorable reviews from several Boston publications.
</item 66>

<item 67>
Pidhirtsi Castle
Pidhirtsi Castle (; ) is a residential castle-fortress located in the village of Pidhirtsi in Lviv Oblast (province) western Ukraine, located eighty kilometers
east of Lviv. It was constructed by Guillaume Le Vasseur de Beauplan between 1635–1640 by order of the Polish-Lithuanian Commonwealth's Grand Crown Hetman
Stanisław Koniecpolski, on the place of the older fortress. The castle was then part of the Kingdom of Poland and it is regarded as the most valuable of
palace-garden complexes in the eastern borderlands (Kresy Wschodnie) of the former Polish-Lithuanian Commonwealth.
</item 67>

<item 68>
Living Loud
Living Loud was a recording project featuring bass player and songwriter Bob Daisley, Uriah Heep drummer Lee Kerslake, guitarist Steve Morse of Deep Purple and
Cold Chisel singer Jimmy Barnes. Deep Purple keyboards player Don Airey made a guest appearance.
</item 68>

<item 69>
Gowran Castle
Gowran Castle is located in the centre of Gowran, County Kilkenny, Ireland. The castle is a manor house and was fully restored between 2013 and 2014.
</item 69>

<item 70>
List of Italian musical terms used in English
Calando quietening Becoming softer and slower Crescendo growing Becoming louder Decrescendo shrinking Becoming softer Diminuendo dwindling Becoming softer Forte
strong Loud Fortissimo very strong Very loud Marcato marked A note played forcefully Mezzo forte half - strong Moderately loud Piano gentle Soft Pianissimo very
gentle Very soft Mezzo piano half - gentle Moderately soft Sforzando strained Sharply accented Stentato in the manner of Stentor Loud, boisterous Tremolo
trembling A rapid repetitive variation in the volume (or pitch) of a tone Messa di voce placing the voice A style of singing involving changing volume while
holding a single note
</item 70>

<item 71>
The X Factor (British series 7)
They were safe each week, never once being in the bottom two. For weeks 8 and 9, they performed ``Summer of 69 ''and`` You Are So Beautiful'' in week 8 and
``Only Girl (in the World) ''and`` Chasing Cars'' in week 9. They were safe both times, making it to the final live show, being the first ever manufactured
group to do so. In week 10, they performed ``Your Song ''. After performing`` Torn'' in the final, One Direction finished in third place behind runner - up
Rebecca Ferguson and winner Matt Cardle.
</item 71>

<item 72>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 72>

<item 73>
Armor for Sleep
Armor for Sleep was an American rock band from New Jersey, formed in 2001. They disbanded in 2009. Their final lineup consisted of lead vocalist, guitarist, and
songwriter Ben Jorgensen, lead guitarist PJ DeCicco, bassist Anthony DiIonno and drummer Nash Breen.
</item 73>

<item 74>
Arthur's Seat
Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335
million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky
crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and
the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
</item 74>

<item 75>
Up the Elephant and Round the Castle
Up the Elephant and Round the Castle is a British television sitcom, which aired from 1983 to 1985, and was produced by Thames Television for the ITV network.
Starring comedian Jim Davidson, who played the role of Jim London, the show spawned a sequel, "Home James!", which was also made by Thames. "Home James" ran
from 1987 to 1990. "Up the Elephant and Round the Castle" also gave early exposure to Anita Dobson.
</item 75>

<item 76>
Central Park Brass
Central Park Brass is a performing Quintet formed in 2002 to play an annual series of brass chamber music concerts in New York City’s Central Park.
</item 76>

<item 77>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 77>

<item 78>
Mitzi Meyerson
She was born into a musical family in Chicago, Illinois, where she began her concert career at the age of seven. After completing her university and graduate
studies in Chicago and Oberlin, Ohio, she moved to London to co-found the ensemble Trio Sonnerie (with Monica Huggett and Sarah Cunningham), with whom she
performed and recorded extensively.
</item 78>

<item 79>
Fonthill (house)
Fonthill, also known as Fonthill Castle, was the home of the American archeologist and tile maker Henry Chapman Mercer, in Doylestown, Pennsylvania.
</item 79>

<item 80>
Kansas City Symphony
The Kansas City Symphony (KCS) is a United States symphony orchestra based in Kansas City, Missouri. The current music director is conductor Michael Stern. The
Symphony performs at the Kauffman Center for the Performing Arts, located at 1601 Broadway Boulevard.
</item 80>

<item 81>
HMS Leeds Castle (P258)
HMS "Leeds Castle" (P258) was a Castle-class patrol ship built by Hall, Russell & Company of Aberdeen, Scotland for the Royal Navy. She was launched in October
1980 and commissioned the following August. She was involved in the 1982 Falklands War, operating between the British territories of Ascension Island, South
Georgia, and the Falkland Islands as a dispatch vessel commanded by Lieutenant-Commander Colin Hamilton.
</item 81>

<item 82>
Never Too Loud
Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones. It was recorded at Studio 606 in Los Angeles, with the Grammy Award winning
record producer Nick Raskulinecz.
</item 82>

<item 83>
Stirling City Choir
Stirling City Choir was formed in 1951 as Stirling Choral Union. It is a large mixed voice choir based in Stirling, Scotland, which has performed a variety of
mainstream choral works as well as original compositions by members of the choir.
</item 83>

<item 84>
Disney Theatrical Productions
Disney Theatrical Productions Limited (DTP), also known as Disney on Broadway, is the flagship stageplay and musical production company of the Disney Theatrical
Group, a subsidiary of The Walt Disney Studios, a major business unit of The Walt Disney Company.
</item 84>

<item 85>
Anla Courtis
Alan Courtis was born in Buenos Aires, Argentina on February 22, 1972. He studied classical guitar, piano, theory and composition. He holds a degree in
Communication Science from the University of Buenos Aires, where he currently runs an annual music workshop. He played electric guitar in diverse bands and in
1993 he co-founded the group Reynols. With this group he has released more than one hundred CDs and vinyls worldwide in labels like Trente Oiseaux, Digital
Narcis, Drone Records, Locust, Sedimental, Beta-Lactam Ring Records, Celebrate Psi Phenomenon, RRR, Audiobot Records, Roaratorio, JDK, Reverse, Matching Head,
American Tapes, Last Visible Dog, Carbon Records, Mikroton, etc.
</item 85>

<item 86>
An-Nekhel Fortress
The Fortress of an-Nekhel is a Ksar (castle) located in the Nekhel Municipality of the Sinai Peninsula in Egypt. It holds a strategic location at the exact
center of the peninsula. Excavations at the site have revealed remains dating from Ancient Egypt. It has historically been an important stop and staging ground
for Muslim pilgrims undertaking the Hajj or Umra, holy Muslim pilgrimages.
</item 86>

<item 87>
Orpheus Club of Philadelphia
The Orpheus Club is a men's singing club based in Philadelphia, the largest city in the state of Pennsylvania, United States, and is the oldest of its kind in
the United States. It was founded on December 7, 1872, when twenty-two members performed at the Musical Fund Hall on Locust Street in Philadelphia.
</item 87>

<item 88>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 88>

<item 89>
Comfortably Numb
After leaving Pink Floyd, Waters first performed ``Comfortably Numb ''at the 1990 concert staging of The Wall -- Live in Berlin on 21 July 1990. The event's
purpose was to commemorate the fall of the Berlin Wall. Roger Waters sang lead, Van Morrison sang Gilmour's vocal parts backed by Rick Danko and Levon Helm of
The Band, with guitar solos by Rick Di Fonzo and Snowy White, and backup by the Rundfunk Orchestra & Choir. This version was used in the Academy Award - winning
2006 film The Departed, directed by Martin Scorsese. It is also heard in the TV show episode of The Sopranos, titled`` Kennedy and Heidi'', when Christopher
Moltisanti plays The Departed soundtrack on his car stereo before a serious accident. Van Morrison's 2007 compilation album, Van Morrison at the Movies --
Soundtrack Hits includes this version.
</item 89>

<item 90>
Castle on the Hill
``Castle on the Hill ''Single by Ed Sheeran from the album ÷ Released 6 January 2017 (2017 - 01 - 06) Format Digital download Recorded 2016 Genre Folk - pop pop
rock Length 4: 21 Label Asylum Atlantic Songwriter (s) Ed Sheeran Benjamin Levin Producer (s) Ed Sheeran Benny Blanco Ed Sheeran singles chronology`` Lay It All
on Me'' (2015) ``Castle on the Hill ''(2017)`` Shape of You'' (2017) ``Lay It All on Me ''(2015)`` Castle on the Hill'' (2017) ``Shape of You ''(2017) Music
video`` Castle on the Hill'' on YouTube
</item 90>

<item 91>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 91>

<item 92>
Al gran sole carico d'amore
Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on
plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the
libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at
the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's
strong political activism through the mid-1970s.
</item 92>

<item 93>
Stanley Theater (Jersey City, New Jersey)
In 1983, the building was purchased by the Watch Tower Society for use as a convention and assembly hall for Jehovah's Witnesses. Thousands of Witness
volunteers worked over a nine - month period to renovate the theater. Beginning in October 2012, the theater underwent further renovation by over 2,000 Witness
volunteers from across the United States.
</item 93>

<item 94>
Hall of Great Western Performers
The Hall of Great Western Performers is a Hall of Fame at the National Cowboy & Western Heritage Museum in Oklahoma City, Oklahoma, United States. It is
sometimes referred to as the "Western Performers Hall of Fame". It is a presentation that explores the various ways the west has been interpreted in literature
and film.
</item 94>

<item 95>
Live Life Loud
Live Life Loud is the fourth studio album from Christian rock band Hawk Nelson. It was released on September 22, 2009. According to Daniel Biro, the dog on the
cover is lead vocalist Jason Dunn's dog Murphy. The album was packaged with a pair of 3D glasses that are needed to be worn to view the album's CD booklet which
is printed in 3D.
</item 95>

<item 96>
Cork (city)
Cork features architecturally notable buildings originating from the Medieval to Modern periods. The only notable remnant of the Medieval era is the Red Abbey.
There are two cathedrals in the city; St. Mary's Cathedral and Saint Fin Barre's Cathedral. St Mary's Cathedral, often referred to as the North Cathedral, is
the Catholic cathedral of the city and was begun in 1808. Its distinctive tower was added in the 1860s. St Fin Barre's Cathedral serves the Protestant faith and
is possibly the more famous of the two. It is built on the foundations of an earlier cathedral. Work began in 1862 and ended in 1879 under the direction of
architect William Burges.
</item 96>

<item 97>
Naked City (band)
Naked City was an avant-garde music group led by saxophonist and composer John Zorn. Active primarily in New York City from 1988 to 1993, Naked City was
initiated by Zorn as a "composition workshop" to test the limits of composition (and improvisation) in a traditional rock band lineup. Their music incorporated
elements of jazz, surf, progressive rock, classical, heavy metal, grindcore, country, punk rock, and other genres.
</item 97>

<item 98>
Duluth Superior Symphony Orchestra
The Duluth Superior Symphony Orchestra (DSSO) is an American orchestra based in Duluth, Minnesota. Founded in 1932 as the Duluth Civic Orchestra, it became the
city's first permanent symphony orchestra. In 2000, it performed the North American premiere of "Spring Symphony" by Chinese composer Xiao-Gang Ye. Since 1966,
the DSSO has performed at the Duluth Entertainment Convention Center (DECC) Auditorium. The orchestra's season runs from September to May each year.
</item 98>

<item 99>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 99>

<item 100>
Eutaw Place Temple
Eutaw Place Temple is a large, eclectically-styled former synagogue on Eutaw Place in the Bolton Hill neighborhood of Baltimore, Maryland. The temple was
constructed to serve the German Jewish immigrant community. Originally built as a synagogue for the Temple Oheb Shalom congregation, the property was sold to
the Prince Hall Masons in 1960. It was built in 1892 as the second home of the Oheb Shalom congregation, and borrows design elements from the Great Synagogue of
Florence. The architect was Joseph Evans Sperry of Baltimore.
</item 100>
=== END ITEM id=a1624034dc9a8e65 ===
