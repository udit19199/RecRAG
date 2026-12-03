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

=== ITEM id=57b26a4325f8c464 ===
Gold sentences and facts:
Sentence 0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 0.0: Casa Loma is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 0.1: Casa Loma is named Spanish for 'Hill House'.
  Fact 0.2: Casa Loma is now a historic house museum and landmark.
  Fact 0.3: Casa Loma was constructed from 1911 to 1914.
  Fact 0.4: Casa Loma was built as a residence for financier Sir Henry Pellatt.
  Fact 0.5: The architect of Casa Loma was E. J. Lennox.
  Fact 0.6: E. J. Lennox designed several other city landmarks.
  Fact 0.7: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
Sentence 1: Danko Jones is a Canadian rock trio from Toronto, Ontario. The band consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox (drums). The band's rock music includes elements of punk and they are known for their humorous lyrics and energetic live shows.
  Fact 1.0: Danko Jones is a Canadian rock trio from Toronto, Ontario.
  Fact 1.1: The band Danko Jones consists of Danko Jones (vocals/guitar).
  Fact 1.2: The band Danko Jones consists of John 'JC' Calabrese (bass guitar).
  Fact 1.3: The band Danko Jones consists of Rich Knox (drums).
  Fact 1.4: The band's rock music includes elements of punk.
  Fact 1.5: The band is known for its humorous lyrics.
  Fact 1.6: The band is known for its energetic live shows.
Sentence 2: Born A Lion is the debut album by Canadian rock band Danko Jones. The album debuted at #51 on the Canadian Albums Chart.
  Fact 2.0: Born A Lion is the debut album by Canadian rock band Danko Jones.
  Fact 2.1: The album Born A Lion debuted at #51 on the Canadian Albums Chart.

Retrieved items:
<item 1>
Lion (automobile)
The Lion was an automobile built in Adrian, Michigan, United States, by the Lion Motor Car Company from 1909-12. The Lion had a four-cylinder 40 hp engine, and
was available in at least three body types. The 1912 model cost $1,600 and came equipped with internal expanding brakes with drums of diameter. A fire in 1912
destroyed 150 cars in the factory, and the company never recovered and closed. Only two examples remain; one in a museum in Adrian, Michigan and another in
Australia.
</item 1>

<item 2>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 2>

<item 3>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994) as the main antagonist. The character is voiced by
Jeremy Irons while his singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his
singing voice. Subsequently, Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced
entirely by Cummings, and has a non speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role
of Scar was originated by John Vickery.
</item 3>

<item 4>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 4>

<item 5>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 5>

<item 6>
Honey in the Lion's Head
Honey in the Lion's Head is an album by folk singer/guitarist Greg Brown. It is his second release on the Trailer Records label.
</item 6>

<item 7>
Things I Know to Be True
Things I Know To Be True is a theatre production produced by State Theatre Company South Australia and Frantic Assembly, directed by Geordie Brookman and Scott
Graham. It was written by Andrew Bovell and features the music of Nils Frahm. The play is naturalistic but features a great use of non-naturalistic physical
movement to emphasise the emotional connection between the characters - following the story of the Price Family and their problems. The play is set in Adelaide,
Australia, which is where the play held its World Premiere in May 2016. It subsequently toured the United Kingdom twice.
</item 7>

<item 8>
Katzenstein Castle
Katzenstein Castle is one of the oldest remaining Hohenstaufen castles in Germany. It is located in a borough that shares its name with the castle in the
Dischingen municipality of the Heidenheim district of Baden-Württemberg. The castle is open to visitors and contains several dining rooms as well as hotel
rooms.
</item 8>

<item 9>
Castle Rock (TV series)
Castle Rock is an upcoming American psychological horror web television series based on the stories of Stephen King, intertwining characters and themes from the
fictional town of Castle Rock. It is set to premiere in mid-2018 on Hulu.
</item 9>

<item 10>
Vyshnivets Palace
The Vyshnivets Palace () or the Wiśniowiecki Palace () is located in the urban-type settlement of Vyshnivets (near the city of Zbarazh) in Ternopil Oblast of
western Ukraine. Historically, it was the main seat of the Wiśniowiecki princely family which takes its name from this castle.
</item 10>

<item 11>
Londonskaya Hotel
The building housing the Londonskaya Hotel was originally constructed between 1826–1828 as a private residence, designed by architect Francesco Boffo in the
early Italian Renaissance style. The hotel was opened in 1846 by Jean-Batiste Karuta, a French confectioner. It was significantly remodeled from 1899–1900 by
architect J.M. Dmitrenko, and renovated in 1988. The name of the hotel, like the nearby "Bristol Hotel", is thought to have suggested luxury at that time.
</item 11>

<item 12>
Lateduster
Lateduster is an American instrumental music group from Minneapolis, Minnesota. It was most active between 1999 and 2003, with reunion shows in 2005 and 2011.
The band's core members were Andrew Broder, Martin Dosh, JG Everest and Bryan Olson.
</item 12>

<item 13>
BC Lions
The BC Lions are a professional Canadian football team competing in the West Division of the Canadian Football League (CFL). Based in Vancouver, British
Columbia, the Lions play their home games at BC Place.
</item 13>

<item 14>
Winhill/Losehill
Winhill/Losehill is a Swedish six-member musical band from Umeå, Sweden led by vocalist Jonas Svennem Lundberg. The band's name is taken from two mountains
located in the English village of Hope, Derbyshire, namely Win Hill and Lose Hill. It is a tribute to the location where Jonas Svennem Lundberg took part in a
folk music camp at a younger age.
</item 14>

<item 15>
Stanley Theater (Jersey City, New Jersey)
In 1983, the building was purchased by the Watch Tower Society for use as a convention and assembly hall for Jehovah's Witnesses. Thousands of Witness
volunteers worked over a nine - month period to renovate the theater. Beginning in October 2012, the theater underwent further renovation by over 2,000 Witness
volunteers from across the United States.
</item 15>

<item 16>
Iron Maiden
Iron Maiden were formed on Christmas Day in 1975 by bassist Steve Harris shortly after he left his previous group, Smiler. Harris attributes the band's name to
a film adaptation of The Man in the Iron Mask from the novel by Alexandre Dumas, the title of which reminded him of the iron maiden torture device. After months
of rehearsal, Iron Maiden made their debut at St. Nicks Hall in Poplar on 1 May 1976, before taking up a semi-residency at the Cart and Horses Pub in Maryland
Point, Stratford.
</item 16>

<item 17>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 17>

<item 18>
Born a Lion
Born A Lion is the debut album by Canadian rock band Danko Jones. The album debuted at #51 on the Canadian Albums Chart.
</item 18>

<item 19>
Golden Nugget Atlantic City
Golden Nugget Atlantic City Location Atlantic City, New Jersey Address 1 Castle Boulevard Opening date June 19, 1985; 32 years ago (June 19, 1985) Theme Gold
Rush No. of rooms 728 Total gaming space 74,252 sq ft (6,898.2 m) Signature attractions Farley State Marina The Deck Notable restaurants Chart House Lillie's
Asian Cuisine Vic & Anthony's Casino type Land Owner Landry's, Inc. Previous names Trump's Castle Trump Marina Renovated in 1997, 2006, 2011 Website
www.goldennugget.com/atlantic city
</item 19>

<item 20>
Saturday Night Live (season 5)
To keep the show going, Lorne Michaels upgraded many of the show's writers to featured cast member status: Peter Aykroyd (Dan's brother), Jim Downey, Brian
Doyle-Murray (Bill's brother), Don Novello, Tom Schiller and Alan Zweibel. Band leader Paul Shaffer also joined the cast, becoming the first person from the
"SNL" band to become a cast member. Harry Shearer joined the show as a featured cast member and was promoted to repertory status during the season.
</item 20>

<item 21>
Old Mother Riley's Circus
Old Mother Riley's Circus is a 1941 British comedy film directed by Thomas Bentley and starring Arthur Lucan, Kitty McShane and John Longden. Old Mother Riley
takes over a struggling circus and makes a huge success of it. The trade ad poster proclaims, "A LAUGH - A YELL - A ROAR - A LUCANQUAKE!" The film was made at
the Rock Studios in Elstree by British National Films. It was the final film by Bentley, who had been a leading British director during the silent era and early
sound era.
</item 21>

<item 22>
Volksbühne
The Volksbühne was built during the years 1913 to 1914 and was designed by Oskar Kaufmann, with integrated sculpture by Franz Metzner. It opened on December 30,
1914 and has its origin in an organization known as the "Freie Volksbühne" ("Free People's Theater") founded in 1890 by Bruno Wille and Wilhelm Bölsche, which
sketched out the vision for a theater "of the people" in 1892. The goal of the organization was to promote the naturalist plays of the day at prices accessible
to the common worker. The original slogan inscribed on the edifice was "Die Kunst dem Volke" ("Art to the people"). During World War II, the theatre was heavily
damaged like much of the rest of Berlin. From 1950 to 1954, it was rebuilt according to the design of architect Hans Richter.
</item 22>

<item 23>
Kansas City Symphony
The Kansas City Symphony (KCS) is a United States symphony orchestra based in Kansas City, Missouri. The current music director is conductor Michael Stern. The
Symphony performs at the Kauffman Center for the Performing Arts, located at 1601 Broadway Boulevard.
</item 23>

<item 24>
Lamb of God (band)
In 1994, guitarists Mark Morton and Matt Conner, bassist John Campbell and drummer Chris Adler started a band named Burn the Priest. The band members knew each
other from the college they were all attending, Virginia Commonwealth University, in Richmond, Virginia. Morton and Conner left the band soon after its
inception to pursue a master's degree and work on other bands respectively. Adler and Campbell replaced Morton with Abe Spear. For the next five years, the band
practiced in Richmond and around Virginia. In 1995, the band released its self-titled first demo. After the demo, Burn the Priest recorded two split EPs with
Agents of Satan and ZED respectively. After the band's first three demos, Burn the Priest added vocalist Randall Blythe to its line up.
</item 24>

<item 25>
Bluebeard's Castle
Bluebeard's Castle (; literally: "The Blue-Bearded Duke's Castle") is a one-act expressionist opera by Hungarian composer Béla Bartók. The libretto was written
by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by Charles Perrault. The
opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard (), and his new wife Judith (); the two have just eloped and
Judith is coming home to Bluebeard's castle for the first time.
</item 25>

<item 26>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 26>

<item 27>
Liam Garrigan
Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage
Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is
best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last
Knight.
</item 27>

<item 28>
Cirque Calder
Cirque Calder is an artistic rendering of a circus created by the American artist Alexander Calder. It involves wire models rigged to perform the various
functions of the circus performers they represent, from contortionists to sword eaters to lion tamers. The models are made of various items, generally wire and
wood. Calder began improvising performances of this circus during his time in Paris. He would comment in French during the performance.
</item 28>

<item 29>
Lockroy
Born in Turin as the son of Baron General Henri Simon, who forbade his son's use of his surname in an artistic career, Joseph-Philippe Simon began as an actor
under the pseudonym Lockroy at the Odéon-Théâtre de l'Europe and the Comédie-Française in Paris before devoting himself entirely to writing. For a few months in
1848 he served as provisional administrator of the Comédie-Française.
</item 29>

<item 30>
Up the Elephant and Round the Castle
Up the Elephant and Round the Castle is a British television sitcom, which aired from 1983 to 1985, and was produced by Thames Television for the ITV network.
Starring comedian Jim Davidson, who played the role of Jim London, the show spawned a sequel, "Home James!", which was also made by Thames. "Home James" ran
from 1987 to 1990. "Up the Elephant and Round the Castle" also gave early exposure to Anita Dobson.
</item 30>

<item 31>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 31>

<item 32>
San Pietro in Ciel d'Oro
San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in
the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick,
with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which
lies before its façade.
</item 32>

<item 33>
Billiken
Today, the Billiken is the official mascot of Saint Louis University and St. Louis University High School, both Jesuit institutions located in St. Louis. The
Billiken is also the official mascot of the Royal Order of Jesters, an invitation only Shriner group, affiliated with Freemasonry. The Billiken also became the
namesake of Billiken Shokai, the Japanese toy & model manufacturing company (established 1976).
</item 33>

<item 34>
An-Nekhel Fortress
The Fortress of an-Nekhel is a Ksar (castle) located in the Nekhel Municipality of the Sinai Peninsula in Egypt. It holds a strategic location at the exact
center of the peninsula. Excavations at the site have revealed remains dating from Ancient Egypt. It has historically been an important stop and staging ground
for Muslim pilgrims undertaking the Hajj or Umra, holy Muslim pilgrimages.
</item 34>

<item 35>
Buckingham Palace
Various owners leased it from royal landlords and the freehold was the subject of frenzied speculation during the 17th century. By then, the old village of Eye
Cross had long since fallen into decay, and the area was mostly wasteland. Needing money, James I sold off part of the Crown freehold but retained part of the
site on which he established a 4-acre (16,000 m2) mulberry garden for the production of silk. (This is at the northwest corner of today's palace.) Clement
Walker in Anarchia Anglicana (1649) refers to "new-erected sodoms and spintries at the Mulberry Garden at S. James's"; this suggests it may have been a place of
debauchery. Eventually, in the late 17th century, the freehold was inherited from the property tycoon Sir Hugh Audley by the great heiress Mary Davies.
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
Arthur's Seat
Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335
million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky
crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and
the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
</item 37>

<item 38>
Lair of the Lion
Lair of the Lion is a paranormal/romance written by American author Christine Feehan. Unlike most for her other works, this novel is not part of an ongoing
series and isn’t set in the present day. "Lair of the Lion" is set in Italy.
</item 38>

<item 39>
Pidhirtsi Castle
Pidhirtsi Castle (; ) is a residential castle-fortress located in the village of Pidhirtsi in Lviv Oblast (province) western Ukraine, located eighty kilometers
east of Lviv. It was constructed by Guillaume Le Vasseur de Beauplan between 1635–1640 by order of the Polish-Lithuanian Commonwealth's Grand Crown Hetman
Stanisław Koniecpolski, on the place of the older fortress. The castle was then part of the Kingdom of Poland and it is regarded as the most valuable of
palace-garden complexes in the eastern borderlands (Kresy Wschodnie) of the former Polish-Lithuanian Commonwealth.
</item 39>

<item 40>
HMS Leeds Castle (P258)
HMS "Leeds Castle" (P258) was a Castle-class patrol ship built by Hall, Russell & Company of Aberdeen, Scotland for the Royal Navy. She was launched in October
1980 and commissioned the following August. She was involved in the 1982 Falklands War, operating between the British territories of Ascension Island, South
Georgia, and the Falkland Islands as a dispatch vessel commanded by Lieutenant-Commander Colin Hamilton.
</item 40>

<item 41>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 41>

<item 42>
Ludwig von Lahnstein
Ludwig von Lahnstein is a fictional character of the German soap opera "Verbotene Liebe (Forbidden Love)". The character is played by actor Krystian Martinek.
He appeared from 22 December 2009 to the character's death on 23 April 2013.
</item 42>

<item 43>
Landesmuseum Württemberg
The museum's main location is the Old Castle in Stuttgart. The nearby granary and the cellar of the New Castle also contain parts of the collections as well as
Waldenbuch Castle outside of Stuttgart.
</item 43>

<item 44>
Lazer Team
Lazer Team is a 2015 American science fiction action comedy film directed, produced, and co-written by Matt Hullum. The first feature film produced by Rooster
Teeth, it stars Burnie Burns, Gavin Free, Michael Jones, Colton Dunn, Allie DeBerry, and Alan Ritchson. The film follows the Lazer Team, a group of four who
find themselves responsible for the fate of the planet upon discovering an alien crash site containing a battle suit.
</item 44>

<item 45>
Naked City (band)
Naked City was an avant-garde music group led by saxophonist and composer John Zorn. Active primarily in New York City from 1988 to 1993, Naked City was
initiated by Zorn as a "composition workshop" to test the limits of composition (and improvisation) in a traditional rock band lineup. Their music incorporated
elements of jazz, surf, progressive rock, classical, heavy metal, grindcore, country, punk rock, and other genres.
</item 45>

<item 46>
Eutaw Place Temple
Eutaw Place Temple is a large, eclectically-styled former synagogue on Eutaw Place in the Bolton Hill neighborhood of Baltimore, Maryland. The temple was
constructed to serve the German Jewish immigrant community. Originally built as a synagogue for the Temple Oheb Shalom congregation, the property was sold to
the Prince Hall Masons in 1960. It was built in 1892 as the second home of the Oheb Shalom congregation, and borrows design elements from the Great Synagogue of
Florence. The architect was Joseph Evans Sperry of Baltimore.
</item 46>

<item 47>
Hyderabad
Although the city is not particularly noted for theatre and drama, the state government promotes theatre with multiple programmes and festivals in such venues
as the Ravindra Bharati, Shilpakala Vedika and Lalithakala Thoranam. Although not a purely music oriented event, Numaish, a popular annual exhibition of local
and national consumer products, does feature some musical performances. The city is home to the Telugu film industry, popularly known as Tollywood and as of
2012[update], produces the second largest number of films in India behind Bollywood. Films in the local Hyderabadi dialect are also produced and have been
gaining popularity since 2005. The city has also hosted international film festivals such as the International Children's Film Festival and the Hyderabad
International Film Festival. In 2005, Guinness World Records declared Ramoji Film City to be the world's largest film studio.
</item 47>

<item 48>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 48>

<item 49>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 49>

<item 50>
Central Park Brass
Central Park Brass is a performing Quintet formed in 2002 to play an annual series of brass chamber music concerts in New York City’s Central Park.
</item 50>

<item 51>
Hans Bornemann
Hans Bornemann (active from 1448 - d. 1474) was a late Gothic painter who was active in Hamburg. The earliest written mention of him is a record that he
received an inheritance in 1448. He was one of the founders of the Guild of Saint Luke in Hamburg. He was active in the city council of Hamburg, and painted 17
portraits of princes for the Hamburg city hall. After his death his workshop was taken over by Hinrik Funhof, who in 1475 also married Bornemann's widow.
</item 51>

<item 52>
Impression 5 Science Center
The Impression 5 Science Center, is a science museum located in downtown Lansing, Michigan. Formerly known as the "Impression 5 Museum", the center is located
in a historic wagon works factory on the Grand River. The name, "Impression 5", refers to the five senses.
</item 52>

<item 53>
Beauty and the Beast (2017 film)
In Rococo - era France, an enchantress disguised as an old beggar woman arrives at a castle during a ball and offers the host, a coldhearted prince, a rose for
shelter. When he refuses, she transforms him into a beast and his servants into household objects, and erases the castle from the memories of their loved ones.
She casts a spell on the rose and warns the prince that the curse will never lift unless he learns to love another, and earn their love in return, before the
last petal falls.
</item 53>

<item 54>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' 32nd animated feature film The Lion King (1994). The character is voiced by Jeremy Irons
while his singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his singing voice.
Subsequently, Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in both of which he is voiced entirely by
Cummings, as well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by John Vickery.
</item 54>

<item 55>
Van Cleve Opera House
The Van Cleve Opera House was an opera house located in Hartford City, Indiana in the United States. It opened in 1882. As of 1884 it was claimed to be able to
seat 700 people, but in 1902 it was seating 450 patrons. The opera house featured minstrel works, including around 1902, when "Mr. Mikado" by Frank Dumont was
performed. The opera house also hosted academic lectures.
</item 55>

<item 56>
Lion
The lion dance is a traditional dance in Chinese culture in which performers in lion costumes mimic a lion's movements, often with musical accompaniment from
cymbals, drums and gongs. They are performed at Chinese New Year, the August Moon Festival and other celebratory occasions for good luck.
</item 56>

<item 57>
Beauty and the Beast (2017 film)
In Rococo - era France, an enchantress disguised as a beggar arrives at a ball and offers the host, a coldhearted prince, a rose for shelter. When he refuses,
she transforms him into a beast and his servants into household objects, and erases the castle from the memories of their loved ones. She casts a spell on the
rose and warns the prince that the curse will never lift unless he learns to love another, and earn their love in return, before the last petal falls.
</item 57>

<item 58>
Baden-Powell International House
The B P International, more formally known as Baden-Powell International House, is a large, 25-storey three star hotel and conference centre in the
touristically attractive Tsim Sha Tsui on the Kowloon Peninsula, Hong Kong. The formal address is 8 Austin Road.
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
Valencia
World-renowned (and city-born) architect Santiago Calatrava produced the futuristic City of Arts and Sciences (Ciutat de les Arts i les Ciències), which
contains an opera house/performing arts centre, a science museum, an IMAX cinema/planetarium, an oceanographic park and other structures such as a long covered
walkway and restaurants. Calatrava is also responsible for the bridge named after him in the centre of the city. The Music Palace (Palau De La Música) is
another noteworthy example of modern architecture in Valencia.
</item 60>

<item 61>
The Little Orchestra Society
The Little Orchestra Society is an American orchestra based at 330 West 42nd Street, 12th Floor, in New York City. It was founded in 1947 by Thomas Scherman,
who served as its conductor until his death in 1979. From 1979 to 2011 the Orchestra was led by Dino Anagnost. Its membership has ranged between 45 and 60
musicians. The orchestra's name is borrowed from The Little Orchestra of London, which was formed by Felix Mendelssohn during the Bach Revival. In 2013, the
Orchestra named James Judd its new Music Director.
</item 61>

<item 62>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994). The character is voiced by Jeremy Irons while his
singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his singing voice. Subsequently,
Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced entirely by Cummings, and has a non
speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by John
Vickery.
</item 62>

<item 63>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 63>

<item 64>
Cathedral Basilica of Lima
The Basilica Cathedral of Lima, otherwise Lima Cathedral, is a Roman Catholic cathedral located in the Plaza Mayor of downtown Lima, Peru.  Construction began
in 1535, and the building has undergone many reconstructions and transformations since. It retains its colonial structure and facade. It is dedicated to St
John, Apostle and Evangelist.
</item 64>

<item 65>
Casa Loma
Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum
and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other
city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
</item 65>

<item 66>
Great Wolf Resorts
Black Wolf Lodge was founded in 1997 by brothers Jack and Andrew ``Turk ''Waterman, the original owners of Noah's Ark water park in Wisconsin Dells, Wisconsin.
Black Wolf Lodge was purchased by The Great Lakes Company in 1999. Later that year, founders Marc Vaccaro and Bruce Neviaser changed the name to Great Wolf
Lodge and the company headquarters were established in Madison, Wisconsin. In 2001, the company built a second location in Sandusky, Ohio, and named it Great
Bear Lodge. When a third location opened in 2003, the decision was made to place all future parks under the Great Wolf Lodge banner. The name of the Ohio
location was changed to Great Wolf Lodge in 2004. The chain has since added twelve additional locations and has one in development.
</item 66>

<item 67>
African Guitar Summit
The nine musicians rehearsed and arranged for three days, sharing stories and experiences. On the fourth day the group debuted in a concert at CBC's Glenn Gould
Studio. The following three days were spent in CBC Studio 211 recording their self-titled CD. Everything was recorded live off the floor, in one or two takes.
</item 67>

<item 68>
Krimulda Castle
The Krimulda Castle () is located just outside Sigulda, Sigulda municipality, Latvia and is a tourist attraction. The castle dates from the 14th century and was
destroyed in a war in 1601.
</item 68>

<item 69>
Gowran Castle
Gowran Castle is located in the centre of Gowran, County Kilkenny, Ireland. The castle is a manor house and was fully restored between 2013 and 2014.
</item 69>

<item 70>
Armor for Sleep
Armor for Sleep was an American rock band from New Jersey, formed in 2001. They disbanded in 2009. Their final lineup consisted of lead vocalist, guitarist, and
songwriter Ben Jorgensen, lead guitarist PJ DeCicco, bassist Anthony DiIonno and drummer Nash Breen.
</item 70>

<item 71>
The Birth of a Nation (2016 film)
In November 2014, development was underway, and Armie Hammer joined the cast. By April 2015, Aja Naomi King and Gabrielle Union joined the cast. In subsequent
months, Penelope Ann Miller, Jackie Earle Haley, and Mark Boone Junior also joined. Filming took place in Georgia in May 2015 and lasted 27 days. Parker used
the a cappella choir from Wiley College on the soundtrack. Parker had previously been part of a cast that portrayed historical figures from Wiley, in The Great
Debaters.
</item 71>

<item 72>
A Lion Among Men
A Lion Among Men is the third novel in Gregory Maguire's "The Wicked Years" and was released in the UK on October 2, 2008, October 8 in the US, and on October
14, 2008 in the rest of Europe.
</item 72>

<item 73>
Hall of Great Western Performers
The Hall of Great Western Performers is a Hall of Fame at the National Cowboy & Western Heritage Museum in Oklahoma City, Oklahoma, United States. It is
sometimes referred to as the "Western Performers Hall of Fame". It is a presentation that explores the various ways the west has been interpreted in literature
and film.
</item 73>

<item 74>
Castle on the Hill
``Castle on the Hill ''Single by Ed Sheeran from the album ÷ Released 6 January 2017 (2017 - 01 - 06) Format Digital download Recorded 2016 Genre Folk - pop pop
rock Length 4: 21 Label Asylum Atlantic Songwriter (s) Ed Sheeran Benjamin Levin Producer (s) Ed Sheeran Benny Blanco Ed Sheeran singles chronology`` Lay It All
on Me'' (2015) ``Castle on the Hill ''(2017)`` Shape of You'' (2017) ``Lay It All on Me ''(2015)`` Castle on the Hill'' (2017) ``Shape of You ''(2017) Music
video`` Castle on the Hill'' on YouTube
</item 74>

<item 75>
Canova Lions
The Canova Lions, located in front of the Corcoran Gallery of Art in Washington, D.C., are copies of a pair of lions sculpted by Antonio Canova in 1792 for the
tomb of Pope Clement XIII in St Peter's in Rome. The originals were sculpted from marble; these were cast in bronze from molds of the originals. The pieces were
installed in 1860.
</item 75>

<item 76>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 76>

<item 77>
Cardillac
Cardillac is an opera by Paul Hindemith in three acts and four scenes. Ferdinand Lion wrote the libretto based on characters from the short story "Das Fräulein
von Scuderi" by E.T.A. Hoffmann.
</item 77>

<item 78>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 78>

<item 79>
Llanberis F.C.
Llanberis F.C. () are a Welsh football club currently playing in the Welsh Alliance League Division 1. Their ground is located in the centre of the village.
Their nickname is Y Darans.
</item 79>

<item 80>
Blood Stain Child
Blood Stain Child (stylised as BLOOD STAIN CHILD) is a Japanese heavy metal band from the city of Osaka. The band's musical style combines melodic death metal
with electronic and trance. The band formed under the name "Visionquest" (stylised as "VISIONQUEST") in 1999, but changed their name to Blood Stain Child in
2000.
</item 80>

<item 81>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 81>

<item 82>
A Lion's Tale
A Lion's Tale: Around the World in Spandex is an autobiography of professional wrestler, Chris Jericho. It details his life from his early years, to his début
for World Wrestling Entertainment (WWE), on August 9, 1999. The book is followed by a sequel, "", which was released in 2011. A second sequel, "Best in the
World (At What I Have No Idea)", was released in 2014.
</item 82>

<item 83>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 83>

<item 84>
Disney Theatrical Productions
Disney Theatrical Productions Limited (DTP), also known as Disney on Broadway, is the flagship stageplay and musical production company of the Disney Theatrical
Group, a subsidiary of The Walt Disney Studios, a major business unit of The Walt Disney Company.
</item 84>

<item 85>
Buckingham Palace
At the centre of this wing is the famous balcony with the Centre Room behind its glass doors. This is a Chinese-style saloon enhanced by Queen Mary, who,
working with the designer Sir Charles Allom, created a more "binding" Chinese theme in the late 1920s, although the lacquer doors were brought from Brighton in
1873. Running the length of the piano nobile of the east wing is the great gallery, modestly known as the Principal Corridor, which runs the length of the
eastern side of the quadrangle. It has mirrored doors, and mirrored cross walls reflecting porcelain pagodas and other oriental furniture from Brighton. The
Chinese Luncheon Room and Yellow Drawing Room are situated at each end of this gallery, with the Centre Room obviously placed in the centre.
</item 85>

<item 86>
Château de Chalmazel
The Château de Chalmazel, or Château des Talaru is a castle situated in the "commune" of Chalmazel, in the Loire "département" of France. It is located in the
Haut-Forez, between the towns of Saint-Étienne and Thiers. Its name in medieval times was "Saint-Jehan-des-Neiges". The castle dominates the valley of the
Lignon and it was built to be an impregnable fortress on the instructions of the Count of Forez.
</item 86>

<item 87>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 87>

<item 88>
Tenement (band)
Tenement is a three piece rock band from Appleton, Wisconsin formed in 2006. They are often associated with the American hardcore punk scene. Their recorded
output has been described as everything from "noise pop" to "fuzz punk", while in a live setting they are often known for experimentation, improvisation, and
high-energy performance. The visual art of singer/guitarist Amos Pitsch is associated with most of their records, as well as several records by other notable
punk and hardcore bands. In 2016, they were included in "Rolling Stone's" "10 Great Modern Punk Bands".
</item 88>

<item 89>
Lisberg
Lisberg is a community in Bavaria, Germany. It is in the Upper Franconian district of Bamberg and a member of the administrative community
("Verwaltungsgemeinschaft") of Lisberg, lying in the Steigerwald (forest).
</item 89>

<item 90>
Stirling City Choir
Stirling City Choir was formed in 1951 as Stirling Choral Union. It is a large mixed voice choir based in Stirling, Scotland, which has performed a variety of
mainstream choral works as well as original compositions by members of the choir.
</item 90>

<item 91>
Thane to the Throne
Thane to the Throne is the fifth studio album released by American power metal band Jag Panzer, released in 2000. It is a concept album based on William
Shakespeare's Macbeth.
</item 91>

<item 92>
Loew's Grand Theatre
Loew's Grand Theater, originally DeGive's Grand Opera House, was a movie theater at the corner of Peachtree and Forsyth Streets in downtown Atlanta, Georgia, in
the United States. It was most famous as the site of the 1939 premiere of "Gone with the Wind", which was attended by the stars of the film, except for the
African Americans who appeared in it, who were also excluded from the souvenir program. (They were to be segregated and be in the "colored-only" regions if they
were to be present in the theaters at all.)
</item 92>

<item 93>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 93>

<item 94>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 94>

<item 95>
Capital Bars
Capital Bars plc (formerly known as Break for the Border Group plc) is an Irish leisure company based in Dublin. Its core business is the acquisition,
development and operation of bars, hotels and restaurants, all based in Dublin city centre. Brothers Desmond and Liam O'Dwyer control the company as Joint
Managing Directors. After acquiring Capital Bars in 2001, the O’Dwyers took the company private the following year.
</item 95>

<item 96>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 96>

<item 97>
Lion
Singapore derives its name from the Malay words singa (lion) and pora (city/fortress), which in turn is from the Tamil-Sanskrit சிங்க singa सिंह siṃha and पुर
புர pura, which is cognate to the Greek πόλις, pólis. According to the Malay Annals, this name was given by a fourteenth-century Sumatran Malay prince Sang Nila
Utama, who, on alighting the island after a thunderstorm, spotted an auspicious beast that appeared to be a lion on the shore.The lion is a common motif in
Chinese art; it was first used in art during the late Spring and Autumn period (fifth or sixth century BC) and became more popular during the Han Dynasty (206
BC – AD 220) when imperial guardian lions started to be placed in front of imperial palaces for protection. Because lions have never been native to China, early
depictions were somewhat unrealistic; after the introduction of Buddhist art to China in the Tang Dynasty after the sixth century AD, lions were usually
depicted wingless with shorter, thicker bodies and curly manes.
</item 97>

<item 98>
The Philadelphia Brass
The Philadelphia Brass is a touring professional brass quintet based in Philadelphia, Pennsylvania. Noted and acclaimed for its members' excellent musicianship
and humorous dispositions, The Philadelphia Brass has performed in over 500 concerts, toured internationally as well as throughout the United States of America,
and given numerous clinics and master classes. In addition to its status as a performing ensemble, The Philadelphia Brass is committed to public education; the
group has coached musicians of all ages, and each member is a noted music educator.
</item 98>

<item 99>
Queen (band)
On 20 September 2013, Queen + Adam Lambert performed at the iHeartRadio Music Festival at the MGM Grand Hotel & Casino in Las Vegas. On 6 March 2014, the band
announced on Good Morning America that Queen + Adam Lambert will tour North America in Summer 2014. The band will also tour Australia and New Zealand in
August/September 2014. In an interview with Rolling Stone, May and Taylor said that although the tour with Lambert is a limited thing, they are open to him
becoming an official member, and cutting new material with him.
</item 99>

<item 100>
Kanthaugen Freestyle Arena
Venue planning started after Lillehammer was awarded the Olympics in 1988. In the bid, Kanthaugen had been envisaged as the site of the sliding center. In 1989,
the Lillehammer Olympic Organizing Committee (LOOC) proposed that the ski jumping hill and ski stadium instead be located there. Placing venues at Kanthaugen
was controversial, as it would result in permanent encroachments in the one of the town's main recreational areas. Ultimately, only the freestyle arena and ski
jump were placed at Kanthaugen, with the ski stadium placed further away from town. Kanthaugen Freestyle Arena was along with Lysgårdsbakken designed by Økaw
Arkitekter. The area development plan was passed in August 1991. The responsibility for construction originally rested on Lillehammer Municipality, but LOOC
took over responsibility in November 1991. The decision to include aerials in the Olympic program was made in October 1992.
</item 100>
=== END ITEM id=57b26a4325f8c464 ===
