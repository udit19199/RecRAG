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

=== ITEM id=0160dfa9287a9c2d ===
Gold sentences and facts:
Sentence 0:  The tour accompanied the release of the piano-based album "In the Running" and featured pared-back versions of his hits, album tracks, and The Beatles cover "Come Together".
  Fact 0.0: The tour accompanied the release of the piano-based album 'In the Running'.
  Fact 0.1: The tour featured pared-back versions of his hits.
  Fact 0.2: The tour featured pared-back versions of his album tracks.
  Fact 0.3: The tour featured a pared-back version of The Beatles cover 'Come Together'.
Sentence 1:  The song reached the top of the charts in the United States and peaked at No. 4 in the United Kingdom.
  Fact 1.0: The song reached the top of the charts in the United States.
  Fact 1.1: The song peaked at No. 4 in the United Kingdom.

Retrieved items:
<item 1>
Come Together
"Come Together" is a song by the Beatles written primarily by John Lennon and credited to Lennon–McCartney.

 The song is the opening track on the album "Abbey Road" and was also released as a single coupled with "Something".

 The song reached the top of the charts in the United States and peaked at No. 4 in the United Kingdom.
</item 1>

<item 2>
Howard Jones’s 1996 *Live Acoustic America* captures a sold-out Los Angeles show from a worldwide tour, featuring pared-back hits, album tracks, “Come
Together,” and percussionist Carol Steele. Jerry Garcia (1942–1995), Grateful Dead guitarist and vocalist, composed “Sugaree” with Robert Hunter for his 1972
solo album. *Garcia Plays Dylan* compiles 1973–95 live Dylan covers. Bluegrass musician Sandy Rothman
</item 2>

<item 3>
You Keep Me Hangin' On
"You Keep Me Hangin' On" is a 1966 song written and composed by Holland–Dozier–Holland.

 It first became a popular "Billboard" Hot 100 number one hit for the American Motown group The Supremes in late 1966.

 The rock band Vanilla Fudge covered the song a year later and had a top ten hit with their version.

 British pop singer Kim Wilde covered "You Keep Me Hangin' On" in 1986, bumping it back to number one on the "Billboard" Hot 100 in June 1987.

 The single reached number one by two different musical acts in America.

 In the first 32 years of the "Billboard" Hot 100 rock era, “You Keep Me Hangin' On” became one of only six songs to achieve this feat.

 In 1996, country music singer Reba McEntire's version reached number 2 on the US "Billboard" Hot Dance Club Play chart.
</item 3>

<item 4>
25 or 6 to 4
"25 or 6 to 4" is a song written by the American musician Robert Lamm, one of the founding members of the rock/jazz fusion band Chicago.

 It was recorded in 1969 for their second album, "Chicago", with Peter Cetera on lead vocals.

 The album was released in January 1970 and the song was edited and released as a single in June of that same year, climbing to number four on the U.S.
"Billboard" Hot 100 chart and number seven on the UK Singles Chart.

 It was the band's first song to reach the top five in the U.S.

 This recording features an electric guitar solo using a wah-wah pedal by Chicago guitarist Terry Kath, and a lead vocal line in Aeolian mode.

 It has been included in numerous Chicago compilation albums.
</item 4>

<item 5>
Basie's Beatle Bag
Basie's Beatle Bag is a 1966 studio album by Count Basie and his orchestra, arranged by Chico O'Farrill.

 Basie released a second album of Beatles songs, "Basie on the Beatles", in 1969.
</item 5>

<item 6>
Beatles (song)
"Beatles", written by Sven Olov Bagge and Claes Bure, was the song that, performed by Swedish dansband Forbes, won the Swedish Melodifestivalen 1977.

 The song's lyrics are about the popular 1960s British rock group the Beatles and include the phrase "Yeah, yeah, yeah" as an homage to the Beatles song "She
Loves You".

 Forbes took the song to the United Kingdom for the Eurovision Song Contest 1977, with Anders Berglund as conductor.

 The audience cheered at the song, not unexpectedly since the contest took place in the United Kingdom, but the jury had another opinion.

 The song finished last, with only two points, from West Germany.
</item 6>

<item 7>
Robson & Jerome’s 1995 debut topped the UK chart, selling 2.04 million copies; its 42-day record for reaching two million lasted until Adele’s *25*. Forbes’
Beatles tribute won Sweden’s 1977 selection but finished last at Eurovision. Dylan’s 1978 “Baby, Stop Crying” reached UK #13. Jobim’s “Corcovado” became “Quiet
Nights of Quiet Stars”; Andy Williams and Kitty Kallen recorded it. “
</item 7>

<item 8>
Back in the High Life Again
"Back in the High Life Again" is a 1986 single written by Steve Winwood and Will Jennings and performed by Winwood.

 The single was included on his album "Back in the High Life" and included backing vocals by James Taylor as well as a prominent mandolin played by Winwood.

 "Back in the High Life Again" was Winwood's second number one on the Adult Contemporary chart.

 The single stayed at number one for three weeks and went to number 13 on the "Billboard" Hot 100.
</item 8>

<item 9>
Don't Stop Believing (TV series)
Don't Stop Believing is a British television talent show that aired on Channel 5 in summer 2010.

 It was inspired by the musical comedy-drama "Glee", which airs in the United States on the Fox network.

 The series featured live shows in which musical performance groups competed against each other, with viewers voting on the winner.

 Solo singers were also sought to join a group to represent the United Kingdom on the American glee club circuit.

 The show was hosted by Emma Bunton, and judged by Anastacia, Duncan James, Tamzin Outhwaite and Charles "Chucky" Klapow.

 The programme was shown in simulcast on Irish TV channel 3e and repeated a week later on parent channel TV3 Ireland.

 The show was not renewed for a second series due to low ratings.
</item 9>

<item 10>
Profiles cover pop, R&B, country, and rock releases: Tevin Campbell’s Grammy-nominated “Can We Talk” topped the US R&B chart; Steve Winwood’s “Back in the High
Life Again” reached No. 1 Adult Contemporary, while *Refugees of the Heart* featured a chart-topping rock single. Other highlights include LeAnn Rimes’s
“Looking Through Your Eyes,” Westlife’s UK No. 1 debut “Swear It Again,” and Mar
</item 10>

<item 11>
One Acoustic Night
One Acoustic Night is the third album live by the German hard rock band Bonfire.

 It was released in 2005 by E-M-S Music and is a two-disc album that is a live acoustic performance in Germany.

 It also features a studio song dedicated to the victims of the tsunami disaster in Thailand, recorded in English, German and Spanish.

 Chris Limburg and Thomas Streck were guest musicians that helped with the live performance, which is all in German.

 A DVD was released at the same time of the acoustic performance.
</item 11>

<item 12>
Live Acoustic America
Live Acoustic America is an acoustic live recording of classic Howard Jones songs, released in 1996.

 It was recorded in Los Angeles to a sell out crowd and features Carol Steele on percussion.

 The acoustic tour travelled the world, with Jones playing venues in Europe, the USA and Jamaica.

 The tour accompanied the release of the piano-based album "In the Running" and featured pared-back versions of his hits, album tracks, and The Beatles cover
"Come Together".
</item 12>

<item 13>
Baby, Stop Crying
"Baby, Stop Crying" is a song written by Bob Dylan, released in the summer of 1978 as a single and in a longer album version on "Street Legal".

 It was performed live only during his big-band worldwide tour of 1978.

 The song charted at #13 in the UK and was a top-ten song in much of Europe, although it failed to chart in the United States.
</item 13>

<item 14>
Basie on the Beatles
Basie on the Beatles is an album by pianist and bandleader Count Basie featuring performances recorded in late 1969 and released on the short-lived Happy Tiger
label.

 It was Basie's second album of Beatles' compositions following 1966's "Basie's Beatle Bag" and featured liner notes by Ringo Starr.
</item 14>

<item 15>
Range Life (song)
The single was not commercially released in the USA; it was issued by the band's UK label at the time, Big Cat.

 Both B-sides are outtakes from the "Crooked Rain, Crooked Rain" sessions and are included on the 2004 of that album.

 This song was one of many to be included in the group's greatest hits album "".
</item 15>

<item 16>
The entries cover songs and recordings spanning R&B, rock, pop, and folk. Highlights include Johnny Otis’s 1958 “Willie and the Hand Jive” (US #9), later
covered by Eric Clapton (#26) and George Thorogood; Van Halen’s “Finish What Ya Started,” co-written overnight by Eddie Van Halen and Sammy Hagar; and Johnny
Otis’s “Every Beat of My Heart,” later a major hit for the Pips.
</item 16>

<item 17>
Abbey Road, London
Abbey Road is a thoroughfare in the borough of Camden and the City of Westminster in London, running roughly northwest to southeast through St. John's Wood,
near Lord's Cricket Ground.

 It is part of the B507 road.

 This road is best known for the Abbey Road Studios and the 1969 album, "Abbey Road", by The Beatles.
</item 17>

<item 18>
McLemore Avenue
McLemore Avenue is a 1970 album by Booker T. & the M.G.s, consisting entirely of mostly instrumental covers of songs from the Beatles' album "Abbey Road"
(released only months earlier, in September 1969).

 The title and cover are an homage to the Beatles album, 926 East McLemore Avenue being the address of the Stax Studios in Memphis, as Abbey Road was for EMI
Studios in London, which was soon renamed Abbey Road Studios.
</item 18>

<item 19>
On Top of Old Smoky
"On Top of Old Smokey" is a traditional folk song of the United States.

 As recorded by The Weavers, the song reached the pop music charts in 1951.

 It is catalogued as Roud Folk Song Index No. 414.

 In one version the first verse is the following; for more on the words see below.
</item 19>

<item 20>
Grow Some Funk of Your Own
"Grow Some Funk of Your Own" is a song by Elton John.

 It was released as a single in 1976 and comes from his album "Rock of the Westies".

 It shared its A-side status with "I Feel Like a Bullet (In the Gun of Robert Ford)".

 The song is considered to be one of John's heavier rock songs.

 The song went to #14 on the "Billboard" Hot 100, but in Britain broke a five-year run of successful singles by failing to reach the Top 50 despite extensive
radio play.

 Although the singles chart listed only "Funk" and not "Bullet", the latter song was given equal billing in later "Billboard" singles chart books.
</item 20>
=== END ITEM id=0160dfa9287a9c2d ===

=== ITEM id=6b0b59a179941546 ===
Gold sentences and facts:
Sentence 0: Colonel Charles Hastings Judd (September 8, 1835 – April 18, 1890) was an American businessman, rancher, courtier and politician of the Kingdom of Hawaii.
  Fact 0.0: Charles Hastings Judd was a Colonel.
  Fact 0.1: Charles Hastings Judd was born on September 8, 1835.
  Fact 0.2: Charles Hastings Judd died on April 18, 1890.
  Fact 0.3: Charles Hastings Judd was an American businessman.
  Fact 0.4: Charles Hastings Judd was an American rancher.
  Fact 0.5: Charles Hastings Judd was an American courtier.
  Fact 0.6: Charles Hastings Judd was an American politician of the Kingdom of Hawaii.
  Fact 0.7: Charles Hastings Judd was a businessman, rancher, courtier and politician of the Kingdom of Hawaii.
Sentence 1:  He served as Chamberlain and Colonel of the military staff of King Kalākaua and traveled with the monarch on his 1881 world tour.
  Fact 1.0: Charles Hastings Judd served as Chamberlain to King Kalakaua.
  Fact 1.1: Charles Hastings Judd served as Colonel of the military staff of King Kalakaua.
  Fact 1.2: Charles Hastings Judd traveled with King Kalakaua on his 1881 world tour.
Sentence 2: Kalākaua (November 16, 1836 – January 20, 1891), born David Laʻ amea Kamananakapu Mahinulani Naloiaehuokalani Lumialani Kalākaua and sometimes called The Merrie Monarch, was the last king (and second to last monarch) of the Kingdom of Hawaiʻ i.
  Fact 2.0: Kalakaua was born on November 16, 1836.
  Fact 2.1: Kalakaua died on January 20, 1891.
  Fact 2.2: Kalakaua was born David La'amea Kamananakapu Mahinulani Naloiaehuokalani Lumialani Kalakaua.
  Fact 2.3: Kalakaua is sometimes called The Merrie Monarch.
  Fact 2.4: Kalakaua was the last king of the Kingdom of Hawaii.
  Fact 2.5: Kalakaua was the second-to-last monarch of the Kingdom of Hawaii.

Retrieved items:
<item 1>
Herbert Büchs
Herbert Büchs (20 November 1913 – 19 May 1996) was a Lieutenant General of the German Air Force and a former Luftwaffe staff officer in Nazi Germany's
Oberkommando der Wehrmacht (OKW) during World War II.

 As second adjutant to General Alfred Jodl with the rank of Major he is notable for being present in the conference room when the 20 July plot bomb exploded in
1944.
</item 1>

<item 2>
Barry Rose
Barry Michael Rose OBE, FRAM, FRSCM, Hon.D.Mus, Hon.FGCM, Hon FRCO, M.Univ., (Surrey), born 24 May 1934) is a choir trainer and organist.

 He is best known for founding the choir and the pattern of daily sung Worship at the new Guildford Cathedral in 1961, and later, on 29 July 1981, directing the
music at the wedding of Charles, Prince of Wales and Diana, Princess of Wales formerly Lady Diana Frances Spencer, at St Paul's Cathedral in London.
</item 2>

<item 3>
The entries cover British and Irish figures, families, and titles: Edmund Bartley-Denniss, barrister, Conservative MP, Freemason, and cycling pioneer; several
Mortimers and their royal claims, marriages, and fortunes; the 1405 Tripartite Indenture dividing England and Wales; and Lady Elizabeth Percy. They also trace
Richard Sherman and Miles Barne’s parliamentary careers, peerages including Plunket, Norbury, Cardross, Cowper, and Galway, North
</item 3>

<item 4>
Arthur Tedder, 1st Baron Tedder
Marshal of the Royal Air Force Arthur William Tedder, 1st Baron Tedder, {'1': ", '2': ", '3': ", '4': "} (11 July 1890 – 3 June 1967) was a senior Royal Air
Force commander.

 He was a pilot and squadron commander in the Royal Flying Corps in the First World War and he went on to serve as a senior officer in the Royal Air Force
during the inter-war years when he served in Turkey, Great Britain and the Far East.

 During the Second World War, as Air Officer Commanding RAF Middle East Command, Tedder directed air operations in the Mediterranean and North Africa, including
the evacuation of Crete and "Operation Crusader" in North Africa.

 His bombing tactics became known as the "Tedder Carpet".

 Later in the war Tedder took command of Mediterranean Air Command and in that role was closely involved in the planning of the Allied invasion of Sicily and
then the Allied invasion of Italy.

 When Operation Overlord—the invasion of France—came to be planned, Tedder was appointed Deputy Supreme Commander at Supreme Headquarters Allied Expeditionary
Force under General Eisenhower.
</item 4>

<item 5>
Franz Halder
Franz Halder (30 June 1884 – 2 April 1972) was a German general and the chief of the "Oberkommando des Heeres" staff (OKH, Army High Command) from 1938 until
September 1942, when he was dismissed after frequent disagreements with Adolf Hitler.

 Until December 1941 Halder's military position corresponded to the old Chief of the General Staff position, which during World War I had been the highest
military office in the German Imperial Army.

 Halder's diary during his time as chief of OKH General Staff has been a source for authors that have written about such subjects as Hitler, World War II and
the Nazi Party.

 In William Shirer's "The Rise and Fall of the Third Reich", Halder's diary is cited hundreds of times.
</item 5>

<item 6>
Richard Sherman (MP)
Richard Sherman ("fl."

 1364-1397) was an English ironmonger and property owner in Derby, who served two terms as a bailiff and served two terms as a Member of Parliament from Derby,
being chosen first in November 1384 (serving with John de Stockes) and again in 1391 (with Thomas Docking).
</item 6>

<item 7>
Military reference covering organizations, ranks and honors: Canada’s Staff Clerks Corps dates to 1905; the Ottoman college in Istanbul trained staff officers
in a two-year program. Military staffs manage administration, operations, logistics and information. Germany’s merit-based General Staff was formalized in 1814;
Vietnam’s was founded in 1945. Canada’s 2004 General Campaign Star recognizes campaign service. Ranks discussed include corporal, North Korean chŏnsa, Polish
podpor
</item 7>

<item 8>
HMS Queen Elizabeth March
"HMS Queen Elizabeth March", composed by WO2 bandmaster John Morrish RM, was the winning composition for the 2012 Royal Marines Band Service March Competition,
sponsored by the Aircraft Carrier Alliance.

 The march was written for the first of the new generation, of Royal Navy Queen Elizabeth-class aircraft carriers.
</item 8>

<item 9>
Walter Dornberger
Major-General Dr. Walter Robert Dornberger (6 September 1895 – 27 June 1980) was a German Army artillery officer whose career spanned World War I and World War
II.

 He was a leader of Nazi Germany's V-2 rocket program and other projects at the Peenemünde Army Research Center.
</item 9>

<item 10>
Marisha Chamberlin
Marisha Anne Chamberlain (born January 6, 1952) is an American writer.

 Her most recent work, the libretto for "Mortals & Angels", a collaboration with American composer Carol Barnett, premiered at Carnegie Hall in 2016, a
companion piece to their widely produced collaborative piece, "The World Beloved: A Bluegrass Mass".

 Her stage plays, both original works and adaptations are widely produced.

 Her debut novel, "The Rose Variations", was published by Soho Press in 2009.

 Her play, "Scheherazade", won the Dramatists Guild/CBS National Award, and in her screenplay version, played on public television across the country, and was
screened at the British Film Institute Festival in the category of Best of American Public Television.
</item 10>

<item 11>
Kenneth Anderson (British Army officer)
General Sir Kenneth Arthur Noel Anderson, (25 December 1891 – 29 April 1959) was a senior British Army officer who saw service in both World wars.

 He is mainly remembered as the commander of the British First Army during Operation Torch, the Allied invasion of North Africa.

 He had an outwardly reserved character and did not court popularity either with his superiors or with the public.

 His American superior, General Dwight D. Eisenhower, wrote that he was "blunt, at times to the point of rudeness".

 In consequence he is less well known than many of his contemporaries.

 Richard Mead wrote that "He handled a difficult campaign more competently than his critics suggest, but competence without flair was not good enough for a top
commander in 1944".
</item 11>

<item 12>
Ludwig Beck
Ludwig August Theodor Beck (29 June 1880 – 21 July 1944) was a German general and Chief of the German General Staff during the early years of the Nazi regime in
Germany before World War II.

 Ludwig Beck was never a member of the Nazi Party, though in the early 1930s he supported Adolf Hitler's forceful denunciation of the Versailles Treaty and
belief in the need for Germany to rearm.

 Beck had grave misgivings regarding the Nazi demand that all German officers swear an oath of fealty to the person of Hitler in 1934, though he believed that
Germany needed strong government and that Hitler could successfully provide this so long as he was influenced by traditional elements within the military rather
than the SA and SS.
</item 12>

<item 13>
Helmuth von Moltke the Younger
Helmuth Johann Ludwig von Moltke (] ; 23 May 1848 – 18 June 1916), also known as Moltke the Younger, was a nephew of "Generalfeldmarschall" (Field Marshal)
Helmuth Karl Bernhard von Moltke and served as the Chief of the German General Staff from 1906 to 1914.

 The two are often differentiated as "Moltke the Elder" and "Moltke the Younger".
</item 13>

<item 14>
Field marshal
Field marshal (or field-marshal, abbreviated as FM) ( , ) is a very senior military rank, ordinarily senior to the general officer ranks.

 Usually it is the highest rank in an army, and when it is, few (if any) persons are appointed to it.

 It is considered as a five-star rank (OF-10) in modern-day armed forces in many countries.

 Promotion to the rank of field marshal in many countries historically required extraordinary military achievement by a general (a wartime victory).

 However, the rank has also been used as a divisional command rank and also as a brigade command rank.

 Examples of the different uses of the rank include Austria-Hungary, Prussia and Germany for an extraordinary achievement; Spain and Mexico for a divisional
command (Spanish: "mariscal de campo" ); and France, Portugal and Brazil for a brigade command (French: "maréchal de camp" , Portuguese: "marechal de campo" ).
</item 14>

<item 15>
Corps of Military Staff Clerks
The Corps of Military Staff Clerks was an administrative corps of the Canadian Army.

 The Headquarters Corps of Military Staff Clerks was established in 1905.
</item 15>

<item 16>
List of Generalobersts
Generaloberst, in English Colonel General, was, in Germany and Austria-Hungary—the German "Reichswehr" and "Wehrmacht", the Austro-Hungarian Common Army, and
the East German National People's Army, as well as the respective police services—the second highest general officer rank, ranking above full general but below
general field marshal.

 It was equivalent to "Generaladmiral" in the "Kriegsmarine" until 1945, or to Flottenadmiral in the "Volksmarine" until 1990.

 The rank was the highest ordinary military rank and the highest military rank awarded in peacetime; the higher rank of general field marshal was only awarded
in wartime by the head of state.

 In general, a Generaloberst had the same privileges as a general field marshal.
</item 16>

<item 17>
Arthur Tedder, 1st Baron Tedder
After the war he served as Chief of the Air Staff, in which role he advocated increased recruiting in the face of many airmen leaving the service, doubled the
size of RAF Fighter Command and implemented arrangements for the Berlin Airlift in 1948.

 After the war he held senior positions in business and academia.
</item 17>

<item 18>
Algernon Willis
Admiral of the Fleet Sir Algernon Usborne Willis (17 May 1889 – 12 April 1976) was a Royal Navy officer.

 He served in the First World War and saw action at the Battle of Jutland in May 1916.

 He also served in the Second World War as Commander-in-Chief, South Atlantic in which capacity he led actions against German and Japanese raiding ships.

 He continued his war service as Flag Officer commanding 3rd Battle Squadron and Second in command of the Eastern Fleet and then as Flag Officer commanding
Force H, the force which covered North African Operations, the Allied invasion of Sicily in July 1943 and then the Allied invasion of Italy in September 1943.

 He spent the final years of the war as Commander-in-Chief, Levant, in which capacity he conducted naval operations in support of the Dodecanese Campaign, and
then as Second Sea Lord, in which capacity he arranged the manpower for the campaign in the Pacific Ocean against the Imperial Japanese Navy.

 After the war he served as Commander-in-Chief, Mediterranean Fleet, in which role he was faced with unrest in Mandatory Palestine, before he became
Commander-in-Chief, Portsmouth.
</item 18>

<item 19>
Arthur Power
Admiral of the Fleet Sir Arthur John Power (12 April 1889 – 28 January 1960) was a Royal Navy officer.

 He took part in the First World War as a gunnery officer and saw action in the Dardanelles Campaign.

 During the inter-war years he commanded the gunnery school at HMS "Excellent" and then the aircraft carrier HMS "Ark Royal" .

 During the Second World War he played a leading role in the planning for the Allied invasion of Sicily and for the Allied invasion of Italy and then commanded
the naval forces for the actual landing of V Corps at Taranto in Italy in September 1943.

 He went on to be Commander-in-Chief of the East Indies Fleet in the closing stages of the war and conducted naval strikes on the Imperial Japanese Army in
Borneo and Malaya.

 After the War he became Second Sea Lord and Chief of Naval Personnel, Commander-in-Chief, Mediterranean Fleet and then Commander-in-Chief, Portsmouth.
</item 19>

<item 20>
German General Staff
The German General Staff, originally the Prussian General Staff and officially Great General Staff ("Großer Generalstab"), was a full-time body at the head of
the Prussian Army and later, the German Army, responsible for the continuous study of all aspects of war, and for drawing up and reviewing plans for
mobilization or campaign.

 It existed unofficially from 1806, and was formally established by law in 1814, the first general staff in existence.

 It was distinguished by the formal selection of its officers by intelligence and proven merit rather than patronage or wealth, and by the exhaustive and
rigorously structured training which its staff officers undertook.

 Its rise and development gave the German armed forces a decisive strategic advantage over their adversaries for nearly a century and a half.
</item 20>
=== END ITEM id=6b0b59a179941546 ===

=== ITEM id=16e8263c418a1691 ===
Gold sentences and facts:
Sentence 0: All I Want for Christmas Is You , a Night of Joy and Festivity is the first concert residency by American singer Mariah Carey . Performed annually at the Beacon Theatre in Manhattan , New York , the residency began on December 15 , 2014 , and will conclude on December 22 , 2017 , after completing six legs and thirty - four shows . Billboard revealed that the six dates had sold out with a total of 16,196 tickets while grossing $1.5 million during the first leg of the residency . The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You , with additional non-holiday tracks . The show also included `` a cast of forty , including a gospel choir , a clutch of carolers , several acrobats and a hyperactive round of kid singer / dancers . ''
  Fact 0.0: 'All I Want for Christmas Is You, a Night of Joy and Festivity' is the first concert residency by American singer Mariah Carey.
  Fact 0.1: The residency is performed annually at the Beacon Theatre in Manhattan, New York.
  Fact 0.2: The residency began on December 15, 2014.
  Fact 0.3: The residency will conclude on December 22, 2017.
  Fact 0.4: The residency completes six legs and thirty-four shows.
  Fact 0.5: Billboard revealed that the six dates had sold out with a total of 16,196 tickets.
  Fact 0.6: The six dates grossed $1.5 million during the first leg of the residency.
  Fact 0.7: The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You.
  Fact 0.8: The main set list for the show included additional non-holiday tracks.
  Fact 0.9: The show included a cast of forty.
  Fact 0.10: The show's cast included a gospel choir, a clutch of carolers, several acrobats, and a hyperactive round of kid singer/dancers.

Retrieved items:
<item 1>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ http://www.torontosun.com/2017/07/19/mariah-carey-brings-christmas-concert-series-to-las-vegas Jump up ^
http://windsorstar.com/news/local-news/mariah-carey-cancels-caesars-windsor-show Jump up ^
http://www.etonline.com/mariah-carey-cancels-first-shows-christmas-concert-due-respiratory-infection-91147 Jump up ^
http://www.billboard.com/articles/columns/pop/8038463/mariah-carey-cancels-shows-christmas-tour Jump up ^
http://metro.co.uk/2017/11/25/mariah-carey-cancels-more-christmas-tour-shows-for-a-few-extra-days-rest-7107422/ Jump up ^ http://www.eonline.
</item 1>

<item 2>
All I Want for Christmas Is You, a Night of Joy and Festivity
wikipedia.org/w/index.php?title=All_I_Want_for_Christmas_Is_You,_a_Night_of_Joy_and_Festivity&oldid=819618785 '' Categories : 2014 concert residencies 2015
concert residencies 2016 concert residencies 2017 concert residencies Mariah Carey concert residencies Christmas music Hidden categories : Pages using div col
with deprecated parameters Talk Contents About Wikipedia Español Bahasa Indonesia Português Edit links This page was last edited on 10 January 2018 , at 10 : 27
. Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of
Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 2>

<item 3>
All I Want for Christmas Is You, a Night of Joy and Festivity
195 / 74,089 ( 93 % ) $7,335,589 Cancelled shows ( edit ) Date Venue City Country Reason 2017 November 17 , 2017 Caesars Windsor Windsor Canada `` Artist
illness '' ( Upper respiratory infection ) November 18 , 2017 Chicago Theatre Chicago United States November 20 , 2017 Sands Bethlehem Event Center Bethlehem
November 21 , 2017 Seneca Niagara Events Center Niagara Falls November 22 , 2017 Hard Rock Rocksino Northfield Park Cleveland November 24 , 2017 MGM National
Harbor Washington , D.C. November 25 , 2017 Borgata Hotel Casino & Spa Atlantic City November 28 , 2017 Beacon Theatre New York City December 1 , 2017
References ( edit ) Jump up ^ Lopez , Francisco ( October 31 , 2014 ) . `` Mariah Carey 's ' All I Want For Christmas Is You ' performance at the Beacon NYC ''
. AXS.com . Retrieved January 28 , 2015 . Jump up ^ Gamboa , Glenn ( October 31 , 2014 ) .
</item 3>

<item 4>
Can't Get You Out of My Head
and White '' Kylie Christmas `` It 's the Most Wonderful Time of the Year '' `` Santa Claus Is Comin ' to Town '' `` Winter Wonderland '' `` Christmas Wrapping
'' `` Only You '' `` Every Day 's Like Christmas '' `` I 'm Gonna Be Warm This Winter '' `` 2000 Miles '' `` Have Yourself a Merry Little Christmas '' `` 100
Degrees '' Kylie Christmas : Snow Queen Edition `` Stay Another Day '' `` At Christmas '' `` Wonderful Christmastime '' `` I Wish It Could Be Christmas Everyday
'' `` Christmas Lights '' `` Everybody 's Free ( To Feel Good ) '' `` Night Fever '' Golden `` Dancing '' `` Stop Me from Falling '' `` Raining Glitter '' ARIA
Award for Single of the Year `` You 're the Voice '' by John Farnham ( 1987 ) `` Beds Are Burning '' by Midnight Oil ( 1988 ) `` Under the Milky Way '' by The
Church ( 1989 ) `` Crying in the Chapel '' by Peter Blakeley ( 1990 ) `` I Do n't Wanna Be with Nobody But You '' by Absent Friends ( 1991 ) `` Treaty ( Filthy
Lucre Remix ) '' by Yothu
</item 4>

<item 5>
All I Want for Christmas Is You, a Night of Joy and Festivity
Commercial performance ( edit ) Following the announcement of the residency in October 2014 , tickets for shows on December 15 , 16 , 18 and 20 went on pre-sale
on November 3 for Citigroup cardholders , while general release followed a week later on November 10 . Additional dates for December 21 and 22 were later
released . Billboard later announced that the six dates generated a 100 % attendance , with Carey playing to a total of 16,196 people and the shows grossing
$1,563,173 in total . In October 2015 , a new string of dates were announced once again at the Beacon Theatre with tickets available on October 17 via
Ticketmaster . Set list ( edit ) This set list is representative of the performance on December 18 , 2014 . It is not necessarily representative of all concerts
for the duration of the shows . `` Hark ! The Herald Angels Sing '' / `` Gloria ( In Excelsis Dio ) '' `` Charlie Brown Christmas '' `` Oh Santa ! ''
</item 5>

<item 6>
All I Want for Christmas Is You, a Night of Joy and Festivity
of shows 6 in 2014 8 in 2015 9 in 2016 11 in 2017 34 in total Attendance 65,195 ( 93 % ) Box office $7,335,589 Mariah Carey concert chronology The Elusive
Chanteuse Show ( 2014 ) All I Want for Christmas Is You , a Night of Joy & Festivity ( 2014 - 17 ) Number 1 to Infinity ( 2015 -- 17 ) All I Want for Christmas
Is You , a Night of Joy and Festivity is the first concert residency by American singer Mariah Carey . Performed annually at the Beacon Theatre in Manhattan ,
New York , the residency began on December 15 , 2014 , and will conclude on December 22 , 2017 , after completing six legs and thirty - four shows . Billboard
revealed that the six dates had sold out with a total of 16,196 tickets while grossing $1.5 million during the first leg of the residency .
</item 6>

<item 7>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ Lee , Ashley ( December 19 , 2014 ) . `` Mariah Carey Basks in Christmas Chart Reign at NYC 's Beacon Theater : Concert Review '' . The Hollywood
Reporter . Retrieved January 28 , 2015 . Jump up ^
http://www.etonline.com/news/204548_john_legend_makes_a_surprise_appearance_at_mariah_carey_nyc_concert_watch/ Jump up ^
http://www.rap-up.com/2016/12/09/mariah-carey-r-kelly-perform-the-christmas-song/ Jump up ^ `` Current Boxscore '' . Archived from the original on January 17 ,
2017 . Jump up ^ `` Current Boxscore '' . Archived from the original on January 1 , 2018 . Jump up ^ `` Current Boxscore '' . Archived from the original on
January 10 , 2018 . Jump up ^ http://www.torontosun.
</item 7>

<item 8>
All I Want for Christmas Is You, a Night of Joy and Festivity
All I Want for Christmas is You , a Night of Joy and Festivity - wikipedia All I Want for Christmas is You , a Night of Joy and Festivity Jump to : navigation ,
search All I Want for Christmas Is You , a Night of Joy and Festivity Residency by Mariah Carey Location North America Europe Venue Various Associated albums
Merry Christmas & Merry Christmas II You Start date December 15 , 2014 ( 2014 - 12 - 15 ) End date December 22 , 2017 ( 2017 - 12 - 22 ) Legs 6 No.
</item 8>

<item 9>
All I Want for Christmas Is You, a Night of Joy and Festivity
During the Australasian leg , Carey announced that she would take up residency at the Beacon Theatre in the New York City borough of Manhattan to be performed
annually in December , as a twentieth anniversary celebration of the release of her first Christmas album , Merry Christmas , in 1994 , as well as her second
Christmas album , Merry Christmas II You ( 2010 ) . Carey said in an announcement `` I ca n't imagine being anywhere more special than live on stage , in my
hometown , celebrating with my fans during the Christmas season , my most treasured time of the year , I ca n't wait ! '' Critical reception ( edit ) Jim Farber
of the New York Daily News stated that while Carey `` seemed nervous and out - of - breath , '' the show had `` a strange allure . '' Steven J. Horowitz from
Billboard praised the singer 's first performance at the venue , writing : `` Carey accomplished what she came to do : spread Christmas cheer . '' Jon
Caramanica from The New York Times who also reviewed the first show wrote the singer felt `` utterly at ease '' and commended her engagement with the audience .
</item 9>

<item 10>
All I Want for Christmas Is You, a Night of Joy and Festivity
Billboard . Archived from the original on October 6 , 2017 . Retrieved October 6 , 2017 . ^ Jump up to : Gamboa , Glen ( October 31 , 2014 ) . `` Mariah Carey
sets holiday shows at Beacon Theatre '' . Newsday . Archived from the original on October 6 , 2017 . Retrieved October 6 , 2017 . Jump up ^ Smith , Courtney E.
( November 3 , 2014 ) . `` Mariah Carey Announces NYC Christmas Concerts '' . Radio.com . Archived from the original on October 6 , 2017 . Retrieved October 6 ,
2017 . Jump up ^ Horowitz , Steven J. ( December 16 , 2014 ) . `` Mariah Carey Brings Christmas Cheer to NYC 's Beacon Theater '' . Billboard . Retrieved
January 28 , 2015 . Jump up ^ Caramanica , Jon ( December 16 , 2014 ) .
</item 10>

<item 11>
Can't Get You Out of My Head
Impossible Princess `` Too Far '' `` Cowboy Style '' `` Some Kind of Bliss '' `` Did It Again '' `` Breathe '' Light Years `` Spinning Around '' `` On a Night
Like This '' `` Your Disco Needs You '' `` Please Stay '' `` Butterfly '' `` Kids '' Fever `` Ca n't Get You Out of My Head '' `` In Your Eyes '' `` Love at
First Sight '' `` Come into My World '' Body Language `` Slow '' `` Red Blooded Woman '' `` Chocolate '' Ultimate Kylie `` I Believe in You '' `` Giving You Up
'' X `` 2 Hearts '' `` Wow '' `` In My Arms '' `` Speakerphone '' `` All I See '' `` The One '' Aphrodite `` All the Lovers '' `` Get Outta My Way '' `` Put
Your Hands Up ( If You Feel Love ) '' `` Aphrodite '' `` Better than Today '' A Kylie Christmas `` Let It Snow '' `` Santa Baby '' The Abbey Road Sessions ``
Flower '' Kiss Me Once `` Into the Blue '' `` I Was Gonna Cancel '' `` Sexercize '' `` Beautiful '' Kylie + Garibay `` Black and White '' Kylie Christmas `` It
's the Most Wonderful Time of the Year '' `` Santa Claus
</item 11>

<item 12>
All I Want for Christmas Is You, a Night of Joy and Festivity
The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You , with additional non-holiday tracks . The show also included
`` a cast of forty , including a gospel choir , a clutch of carolers , several acrobats and a hyperactive round of kid singer / dancers . '' Contents ( hide ) 1
Background and development 2 Critical reception 3 Commercial performance 4 Set list 5 Residency dates 5.1 Cancelled shows 6 References Background and
development ( edit ) Mariah Carey released her fourteenth studio album , titled Me . I Am Mariah ... The Elusive Chanteuse , on May 27 , 2014 . It debuted at
number three on the Billboard 200 album chart with opening week sales of 58,000 copies in the United States , and number one on the Top R&B / Hip - Hop Albums
chart . Carey embarked on her eighth concert tour called The Elusive Chanteuse Show in October and November later that year , whereby she performed concerts
throughout East Asia , South East Asia and Australasia .
</item 12>

<item 13>
All I Want for Christmas Is You, a Night of Joy and Festivity
2016 December 16 , 2016 December 17 , 2016 Leg 4 -- North America December 2 , 2017 Beacon Theatre New York City United States N / A N / A N / A December 4 ,
2017 December 5 , 2017 Leg 5 -- Europe December 9 , 2017 AccorHotels Arena Paris France N / A N / A N / A December 10 , 2017 Manchester Arena Manchester England
December 11 , 2017 The O2 Arena London 0 / 1 15,074 / 16,290 ( 92 % ) $1,525,000 Leg 6 -- North America December 14 , 2017 The Colosseum at Caesars Palace Las
Vegas United States 0 / 5 14,533 / 17,434 ( 83 % ) $1,897,495 December 16 , 2017 December 17 , 2017 December 20 , 2017 December 22 , 2017 Total 13 / 21 69,195 /
74,089 ( 93 % ) $7,
</item 13>

<item 14>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ Caramanica , Jon ( December 16 , 2014 ) . `` A Diva and a Holiday , Intertwined '' . The New York Times . Retrieved January 28 , 2015 . Jump up ^ ``
Mariah Carey kicks off Christmas extravaganza in NYC '' . Rap - Up . December 16 , 2014 . Archived from the original on October 6 , 2017 . Retrieved October 6 ,
2017 . ^ Jump up to : `` Billboard Boxscore : : Current Scores '' . Billboard . January 28 , 2015 . Archived from the original on January 28 , 2015 . ^ Jump up
to : Goodman , Jessica ( October 9 , 2015 ) . `` Mariah Carey announces second annual Christmas concert series '' . E ! News . Retrieved October 16 , 2015 .
Jump up ^ Lee , Ashley ( December 19 , 2014 ) .
</item 14>

<item 15>
All I Want for Christmas Is You, a Night of Joy and Festivity
196 / 16,196 ( 100 % ) $1,563,173 December 16 , 2014 December 18 , 2014 December 20 , 2014 December 21 , 2014 December 22 , 2014 Leg 2 -- North America December
8 , 2015 Beacon Theatre New York City United States N / A N / A N / A December 9 , 2015 December 11 , 2015 December 12 , 2015 December 14 , 2015 December 15 ,
2015 December 17 , 2015 December 18 , 2015 Leg 3 -- North America December 5 , 2016 Beacon Theatre New York City United States 7 / 9 23,392 / 24,169 ( 96 % )
$2,369,921 December 7 , 2016 December 8 , 2016 December 10 , 2016 December 11 , 2016 December 13 , 2016 December 14 , 2016 December 16 , 2016 December 17 ,
</item 15>

<item 16>
Mariah Carey’s first concert residency, “All I Want for Christmas Is You, a Night of Joy and Festivity,” ran annually from 2014–17, primarily at New York’s
Beacon Theatre, with 34 shows across six legs. Featuring Christmas favorites, other hits, choir, carolers and dancers, it grossed about $7.34 million; several
2017 dates were canceled because Carey had a respiratory infection.

“All I Want for Christmas Is My Two Front Teeth,”
</item 16>

<item 17>
All I Want for Christmas Is You, a Night of Joy and Festivity
eonline.com/news/896163/mariah-carey-further-postpones-christmas-tour-over-health-issues Book : Merry Christmas II You ( hide ) Mariah Carey Albums Songs Awards
and nominations Singles Videography Performances Studio albums Mariah Carey Emotions Music Box Merry Christmas Daydream Butterfly Rainbow Charmbracelet The
Emancipation of Mimi E = MC2 Memoirs of an Imperfect Angel Merry Christmas II You Me . I Am Mariah ...
</item 17>

<item 18>
All I Want for Christmas Is You, a Night of Joy and Festivity
I Am Mariah ... The Elusive Chanteuse Live albums MTV Unplugged Compilation albums # 1 's Greatest Hits The Remixes The Ballads The Essential Mariah Carey # 1
to Infinity Soundtrack albums Glitter Video albums The First Vision MTV Unplugged + 3 Here Is Mariah Carey Fantasy : Mariah Carey at Madison Square Garden
Around the World # 1 's The Adventures of Mimi Television VH1 Divas American Idol A Christmas Melody Mariah 's World Concert tours Music Box Tour Daydream World
Tour Butterfly World Tour Rainbow World Tour Charmbracelet World Tour The Adventures of Mimi Angels Advocate Tour The Elusive Chanteuse Show The Sweet Sweet
Fantasy Tour All the Hits Tour The # 1 's Tour Concert residencies Live at the Pearl All I Want for Christmas Is You , a Night of Joy and Festivity # 1 to
Infinity Fragrances M by Mariah Carey Luscious Pink Forever Companies Monarc Entertainment Butterfly MC Records Related topics Tommy Mottola Nick Cannon Lionel
Cole James Packer VH1 Divas Book Portal Retrieved from `` https://en.wikipedia.org/w/index.
</item 18>

<item 19>
All I Want for Christmas Is You, a Night of Joy and Festivity
`` Christmas ( Baby Please Come Home ) '' `` Silent Night '' `` Joy to the World '' `` When Christmas Comes '' `` Here Comes Santa Claus ( Right Down Santa
Claus Lane ) '' / `` Housetop Celebration '' `` Christmas Time Is in the Air Again '' `` O Holy Night '' `` Emotions '' `` We Belong Together '' `` Hero '' ``
All I Want for Christmas Is You '' Guest performers John Legend joined Carey to perform `` When Christmas Comes '' at the December 7 , 2016 , show . Legend is
featured on the single release studio version of the track . R Kelly joined Carey to perform a cover of Nat King Cole 's song `` The Christmas Song '' at the
December 8 , 2016 , show . Jussie Smollett joined Carey to perform `` Christmas Time Is in the Air Again '' on December 17 , 2016 . Residency dates ( edit )
Date Venue City Country Sellouts / Shows Attendance / Capacity Revenue Leg 1 -- North America December 15 , 2014 Beacon Theatre New York City United States 6 /
6 16,196 / 16,
</item 19>

<item 20>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ Gamboa , Glenn ( October 31 , 2014 ) . `` Mariah Carey sets holiday shows at Beacon Theatre '' . Newsday . Retrieved January 28 , 2015 . ^ Jump up to
: Farber , Jim ( December 15 , 2014 ) . `` Mariah Carey overdoes herself at wavering Beacon Theatre show : concert review '' . Daily News . New York . Retrieved
January 28 , 2015 . ^ Jump up to : Stern , Bradley ( August 18 , 2014 ) . `` Mariah Carey Announces ' The Elusive Chanteuse Show ' : See The First Tour Dates ''
. Idolator . Archived from the original on October 6 , 2017 . Retrieved October 6 , 2017 . ^ Jump up to : Brandle , Lars ( September 18 , 2014 ) . `` Mariah
Carey Announces ' Elusive Chanteuse ' Tour of Australia '' . Billboard . Archived from the original on October 6 , 2017 .
</item 20>
=== END ITEM id=16e8263c418a1691 ===

=== ITEM id=a09d1b1e6f586120 ===
Gold sentences and facts:
Sentence 0: Ruggero Deodato (born 7 May 1939) is an Italian film director, screenwriter, and actor.
  Fact 0.0: Ruggero Deodato was born on 7 May 1939.
  Fact 0.1: Ruggero Deodato is an Italian film director.
  Fact 0.2: Ruggero Deodato is an Italian screenwriter.
  Fact 0.3: Ruggero Deodato is an Italian actor.
Sentence 1: Alejandro Springall is a Mexican film director and producer.
  Fact 1.0: Alejandro Springall is a Mexican film director.
  Fact 1.1: Alejandro Springall is a Mexican producer.

Retrieved items:
<item 1>
Body Count (1987 film)
Body Count (released in Italy as Camping del Terrore/ Camping Terror) is a 1986 slasher film directed by Ruggero Deodato.

 It was released in Germany as "Body Count: Die Mathematik des Schreckens", and in Denmark as "Shamen".
</item 1>

<item 2>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 2>

<item 3>
Stefan Ruzowitzky
Stefan Ruzowitzky (born 25 December 1961) is an Austrian film director and screenwriter.
</item 3>

<item 4>
Victor Salva
Victor Ronald Salva (born March 29, 1958) is an American film director and screenwriter.

 He directed the films "Powder" (1995) and "Jeepers Creepers" (2001).

 The latter of these has been expanded into a franchise with two sequels that he has also directed.
</item 4>

<item 5>
Chris Gorak
Chris Gorak is an American film director who started as an art director and production designer.

 He directed the 2006 film "Right at Your Door" and the 2011 film "The Darkest Hour".

 Gorak began working in the film industry in the 1990s as an art director.

 In the 2000s, he worked on several films as production designer before becoming a film director.
</item 5>

<item 6>
John Steiner
He found himself in demand in Italy and moved there, appearing in a great number of Italian exploitation and B-films including police actioners ("Violent
Rome"), westerns ("Mannaja"), war films ("The Last Hunter"), nazisploitation ("Deported Women of the SS Special Section"), sci-fi adventure films ("Yor, the
Hunter from the Future"), and horror films, such as Mario Bava's "Shock", Dario Argento's "Tenebrae", and Ruggero Deodato's "Body Count".

 He also became a favourite of famed Italian filmmaker Tinto Brass, featuring in "Salon Kitty", the infamous "Caligula", "Action", and "Paprika".
</item 6>

<item 7>
Vito (film)
Vito is a 2011 documentary produced and directed by Jeffrey Schwarz of the Los Angeles-based production company Automat Pictures.

 The film documents the life of Vito Russo, gay activist, film scholar, and author of "The Celluloid Closet".
</item 7>

<item 8>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 8>

<item 9>
Dan Ouellette
Dan Ouellette is an American artist, illustrator, director, author and production designer.

 He began drawing as a child inspired by Escher, Dalí and Moebius.

 His drawings usually begin with very rough sketches and are intended to capture a moment of tension or eroticism.

 His art pushes his audience into areas where people feel less than comfortable, stating that the "US which is so puritanical, our bodies are usually a great
source of anxiety and fear".

 As a production designer, he has designed over fifteen independent feature films in the past decade as well as numerous commercials and music videos.

 He is best known as the director for the music videos "Blue" and "Looking Glass" by The Birthday Massacre, receiving over 4 million combined views on YouTube,
and has directed music videos for the industrial band Android Lust.

 He has done production design for many films over the years including "Chasing Sleep" starring Jeff Daniels.

 Dan's artwork is strongly themed around surrealism and mostly done in pencil.

 As an artist he has exhibited widely.

 He has been published in numerous anthology art books including "Bio-Mannerism" which also features work by H.R.
</item 9>

<item 10>
Cannibal boom
The cannibal boom is a period in the history of exploitation film, lasting roughly from 1977 to 1981, where cannibal films were at the peak of their popularity
in Grindhouse theaters and cinema.

 Though Umberto Lenzi started the cannibal genre with his film "Man from Deep River" in 1972, it was not until Ruggero Deodato released his film "Last Cannibal
World" in 1977 that the concept of cannibal films began to catch on.

 Although five cannibal films were made in 1977 and 1978, none were released in 1979 (though Deodato's "Cannibal Holocaust" was in the works).

 In February 1980, Deodato released "Cannibal Holocaust", which was the start of a chain of seven similar films to be made and released in the same year.

 The following year, however, in 1981, only two cannibal films were made (one of them was "Cannibal Ferox", second in notoriety only to "Cannibal Holocaust").
</item 10>

<item 11>
Alejandro Springall
Alejandro Springall is a Mexican film director and producer.
</item 11>

<item 12>
Concorde Affaire '79
Concorde Affaire '79 (1979) (Italian: "Affare Concorde" ), also known as The Concorde Affair, is an Italian action thriller directed by Ruggero Deodato and
written by Ernesto Gastaldi and Renzo Genta.

 Released in the same year as "The Concorde ... Airport '79" and featuring actor Joseph Cotten, who appeared in "Airport '77", the film was an attempt by
producers to take advantage of the success of the "Airport" film franchise of the 1970s.
</item 12>

<item 13>
No eres tú, soy yo
No eres tú, soy yo (English: It's not you, it's me ) is a 2010 Mexican romantic comedy directed by Alejandro Springall starring Eugenio Derbez, Alejandra Barros
and Martina García and based on the Argentinean film "No sos vos, soy yo" (2004), written by Juan Taratuto.

 It was produced by Matthias Eherenberg and filmed in Mexico City.
</item 13>

<item 14>
James Dooley (composer)
James Michael "Jim" Dooley (born August 22, 1976 in New York City, New York) is an American film score composer.

 Dooley studied music at New York University, majoring in music composition.

 After finishing the university he moved to Los Angeles, where he studied music with prolific film score composers Christopher Young, Elmer Bernstein and
Leonard Rosenman.

 In 1999, he started working for Hans Zimmer as his chief technical assistant.

 He works in Santa Monica, in Hans Zimmer's film music studio Remote Control Productions (formerly "Media Ventures").

 He composed, arranged, and orchestrated music for films like "" and "The Da Vinci Code".

 He also composed music for "inFAMOUS 2", the Epic Mickey series and worked with Celldweller and Tarja Turunen.

 He released his debut album, "Veiled Nation", in 2013.
</item 14>

<item 15>
Cannibal Holocaust
Cannibal Holocaust is a 1980 Italian cannibal horror film directed by Ruggero Deodato from a screenplay by Gianfranco Clerici.

 It stars Carl Gabriel Yorke, Robert Kerman, Francesca Ciardi, Perry Pirkanen, and Luca Barbareschi.

 Influenced by the works of Mondo director Gualtiero Jacopetti, the film was inspired by Italian media reporting of Red Brigade terrorism.

 The coverage included news reports Deodato believed to be staged, an idea which became an integral aspect of the film's story.

 "Cannibal Holocaust" was filmed primarily in the Amazon rainforest of Colombia with indigenous tribes interacting with American and Italian actors.
</item 15>

<item 16>
Ruggero Deodato
Ruggero Deodato (born 7 May 1939) is an Italian film director, screenwriter, and actor.
</item 16>

<item 17>
Hercules, Prisoner of Evil
Hercules, Prisoner of Evil (Italian: "Ursus il terrore dei Kirghisi" , 'Ursus, Terror of the Kirghiz' ) is a 1964 Italian "peplum" film directed by Antonio
Margheriti and an uncredited Ruggero Deodato.

 Deodato, the official assistant director, replaced Margheriti as he was busy with the completion of the film "The Fall of Rome".

 Deodato actually directed most of the film in actuality but Margheriti was credited as the director.

 The film is filled with a variety of horrific themes and elements, featuring a killer werewolf, and is as much a horror film as it is a peplum.
</item 17>

<item 18>
Tinto Brass
Giovanni "Tinto" Brass (born 26 March 1933) is an Italian filmmaker.

 In the 1960s and 1970s, he directed many critically acclaimed avant-garde films of various genres.

 Today, he is mainly known for his later work in the erotic genre, with films such as "Caligula", "Così fan tutte" (released under the English title "All Ladies
Do It"), "Paprika", "Monella" ("Frivolous Lola") and "Trasgredire".
</item 18>

<item 19>
Antonio De Carlo
Antonio De Carlo, born (1967--) 4, 1967 (age 50 ) in Tijuana, Baja California, Mexico, is a Mexican actor also known as Antonio in the late 1980s and early
1990s.

 He won an Emmy Award in 2005-2006.

 He is president and founder of the "Fundación Cultura Sin Fronteras AC".

 After twelve years out of show business, in 2012 he returned to the soap operas performing "Magic Dragon" one of the main characters for "Miss XV", a
co-production from Televisa México and Nickelodeon directed and produced by Pedro Damian.

 He is also part of the cast of "Muchacha Italiana Viene a Casarse", directed by Pedro Damian (Televisa, México).
</item 19>

<item 20>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 20>
=== END ITEM id=a09d1b1e6f586120 ===
