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

This file has 5 items.

=== ITEM id=1535ff09983f5d08 ===
Gold sentences and facts:
Sentence 0: Baghdad ER is a documentary released by HBO on May 21, 2006.
  Fact 0.0: Baghdad ER is a documentary.
  Fact 0.1: Baghdad ER was released by HBO.
  Fact 0.2: Baghdad ER was released on May 21, 2006.
Sentence 1: Olympia is a 1938 German documentary film written, directed and produced by Leni Riefenstahl, documenting the 1936 Summer Olympics, held in the Olympic Stadium in Berlin, Germany.
  Fact 1.0: Olympia is a documentary film.
  Fact 1.1: Olympia was released in 1938.
  Fact 1.2: Olympia is a German film.
  Fact 1.3: Olympia was written by Leni Riefenstahl.
  Fact 1.4: Olympia was directed by Leni Riefenstahl.
  Fact 1.5: Olympia was produced by Leni Riefenstahl.
  Fact 1.6: Olympia documents the 1936 Summer Olympics.
  Fact 1.7: The 1936 Summer Olympics were held in the Olympic Stadium in Berlin, Germany.

Retrieved items:
<item 1>
Anatomy 2
Anatomy 2 (German: "Anatomie 2" ) is a 2003 German thriller film written and directed by Stefan Ruzowitzky.

 It's the sequel to the 2000 film "Anatomy", that starred Franka Potente.

 The story moves to Berlin for this film.
</item 1>

<item 2>
List of accolades received by The Hurt Locker
"The Hurt Locker" is a 2009 Iraq War film written by Mark Boal and directed by Kathryn Bigelow.

 The film premiered on September 4, 2008 at the 65th Venice International Film Festival, where it competed with "The Wrestler" for the Golden Lion award.

 It was released in Italy by Warner Bros.

 Pictures on October 10, 2008.

 Following a showing at the 33rd Toronto International Film Festival, Summit Entertainment picked the film up for distribution in the United States.

 "The Hurt Locker" was released in the United States on June 26, 2009, with a limited release at four theaters in Los Angeles and New York City.

 The film grossed over $145,000 on its opening weekend, averaging around $36,000 per theater.

 The following weekend, beginning July 3, the film grossed over $131,000 at nine theaters.

 It held the highest per-screen average of any movie playing theatrically in the United States for the first two weeks of its release, gradually moving into the
top 20 chart.

 Summit Entertainment then released "The Hurt Locker" to more screens.
</item 2>

<item 3>
Baghdad Jewish Arabic
Baghdad Jewish Arabic is the Arabic dialect spoken by the Jews of Baghdad and other towns of Southern Iraq.

 This dialect differs from the dialect spoken by the Jews in Northern Iraq, such as Mosul and 'Ana.

 The Baghdadi and Northern dialects may be regarded as subvarieties of Judeo-Iraqi Arabic.

 As with most Judeo-Arab communities, there are likely to be few, if any, speakers of the Judeo-Iraqi Arabic dialects who still reside within Iraq.

 Rather these dialects have been maintained or are facing critical endangerment within respective Judeo-Iraqi diasporas, namely those of Israel and the United
States.

 In 2014, the film "Farewell Baghdad" (Arabic: مطير الحمام; Hebrew: מפריח היונים, lit.

 "The Dove Flyer"), which is performed mostly in Jewish Baghdadi Arabic dialect, became the first film to be almost completely performed in Judeo-Iraqi Arabic.
</item 3>

<item 4>
Baghdad Central Station
Baghdad Central Station is the main train station in Baghdad.

 It links the rail network to the south and the north of Iraq.

 The station was built by the British to designs by J M Wilson, a Scot who had been an assistant to Lutyens in New Delhi and who subsequently set up a practice
of his own in Baghdad.

 Construction started in 1948 and finished in 1953.

 The station is the biggest one in Iraq.
</item 4>

<item 5>
Matthew O'Neill (filmmaker)
Matthew O'Neill is a documentary filmmaker best known for his work on the HBO film "Baghdad ER", for which he and co-creator Jon Alpert won three Emmy Awards.
</item 5>

<item 6>
Anatomy (film)
Anatomy (German: "Anatomie" ) is a 2000 German horror film written and directed by Stefan Ruzowitzky that stars Franka Potente.

 A sequel, "Anatomy 2" ("Anatomie 2") was released in 2003.

 The film was a box-office success in Germany, and Columbia Pictures released the film's English-dubbed version in the United States theatrically.
</item 6>

<item 7>
OP Eiga
OP Eiga (オーピー映画 ) , also known as Ōkura Eiga (大蔵映画 ) is the largest and one of the oldest independent Japanese studios which produce and distribute pink films.
Along with Shintōhō Eiga, Kantō, Million Film, and Kōji Wakamatsu's production studio, Ōkura was one of the most influential studios on the pink film genre.

 Among the many notable pink films released by the studio are Satoru Kobayashi's "Flesh Market" (1962), the first film in the pink film genre.
</item 7>

<item 8>
Film genre
A film genre is a motion picture category based on similarities in either the narrative elements or the emotional response to the film (namely, serious, comic,
etc.).

 Most theories of film genre are borrowed from literary genre criticism.

 The basic genres include fiction and documentary, from which subgenres have emerged, such as docufiction and docudrama.

 Other subgenres include the courtroom and trial-focused drama known as the legal drama.

 Types of fiction which may seem unrelated can also be combined to form hybrid subgenres, such as the melding of horror and comedy in the "Evil Dead" films.

 Other popular combinations are the romantic comedy and the action comedy film.
</item 8>

<item 9>
Cool and the Crazy
Cool and the Crazy is a 1994 American drama film written and directed by Ralph Bakshi and starring Jared Leto and Alicia Silverstone.

 The story revolves around an unhappily married couple in the late 1950s who both lead separate affairs.

 The film was Bakshi's first feature-length live-action film, being primarily known as a director of animated films which heavily utilize live-action sequences,
such as "Fritz the Cat", "Heavy Traffic", "Wizards", "American Pop" and "The Lord of the Rings".
</item 9>

<item 10>
Kathryn Bigelow
Kathryn Ann Bigelow ( ; born November 27, 1951) is an American director, producer, and writer.

 Her films include the vampire Western horror film "Near Dark" (1987), the action crime film "Point Break" (1991), the science fiction action thriller "Strange
Days" (1995), the mystery thriller "The Weight of Water" (2000), the submarine thriller "" (2002), the war film "The Hurt Locker" (2008), the action thriller
war film "Zero Dark Thirty" (2012), the short film "Last Days" (2014), and the period crime drama "Detroit" (2017).

 "The Hurt Locker" won the 2009 Academy Award for Best Picture and the BAFTA Award for Best Film, and was nominated for the 2010 Golden Globe Award for Best
Drama.

 She has also acted as producer and writer for many of her films.
</item 10>

<item 11>
Hysterical Blindness (film)
Hysterical Blindness is a TV movie made for HBO, directed by Mira Nair and starring Gena Rowlands, Uma Thurman, Juliette Lewis and Ben Gazzara.

 The movie premiered on HBO on August 21, 2002 to good reviews.

 In 2003, Uma Thurman won a Golden Globe Award for her portrayal of Debby Miller.

 Ben Gazzara and Gena Rowlands also won Best Supporting Actor/Actress awards for their performances as Virginia Miller and Nick Piccolo at the 2003 Emmy Awards.
</item 11>

<item 12>
Baghdad ER
Baghdad ER is a documentary released by HBO on May 21, 2006.

 It shows the Iraq war from the perspective of a military hospital in Baghdad.

 It has some relatively disturbing scenes in it (e.g. amputations), therefore the U.S. Army is officially warning that military personnel watching it could
experience symptoms of post-traumatic stress disorder (PTSD).
</item 12>

<item 13>
Sarajevo (1940 French film)
Sarajevo (French:De Mayerling à Sarajevo) is a 1940 French historical film directed by Max Ophüls and starring Edwige Feuillère, John Lodge and Aimé Clariond.

 Beginning in the aftermath of the Mayerling Incident the film portrays the love affair and marriage between Archduke Franz Ferdinand of Austria and Sophie,
Duchess of Hohenberg, leading up to their eventual assassination in 1914 in events that triggered the First World War.

 The film was not a commercial or critical success.

 Following the German occupation of France the film was banned, and Ophüls fled into exile for the second time.
</item 13>

<item 14>
Obsession (1976 film)
Obsession is a 1976 psychological thriller/mystery film directed by Brian De Palma, starring Cliff Robertson, Geneviève Bujold, John Lithgow, and Stocker
Fontelieu.

 The screenplay was by Paul Schrader, from a story by De Palma and Schrader.

 Bernard Herrmann provided the film's soundtrack prior to his death in 1975.

 The story is about a New Orleans businessman who is haunted by guilt following the death of his wife and daughter during a kidnapping-rescue attempt.

 Years after the tragedy, he meets and falls in love with a young woman who is the exact look-alike of his long dead wife.
</item 14>

<item 15>
In the Shadow of the Palms
In the Shadow of the Palms (2005) is a documentary produced and directed by the Australian filmmaker Wayne Coles-Janess.

 He filmed it in Iraq prior to, during and after the fall of Saddam Hussein after the United States invasion of 2003.

 An Arab-language film, it documents the changes in Iraqi society and the lives of ordinary Iraqis by focusing on a cross-section of individuals.
</item 15>

<item 16>
Olympia (1938 film)
Olympia is a 1938 German documentary film written, directed and produced by Leni Riefenstahl, documenting the 1936 Summer Olympics, held in the Olympic Stadium
in Berlin, Germany.

 The film was released in two parts: "Olympia 1.

 Teil — Fest der Völker" (Festival of Nations) and "Olympia 2.

 Teil — Fest der Schönheit" (Festival of Beauty).

 It was the first documentary feature film of the Olympic Games ever made.

 Many advanced motion picture techniques, which later became industry standards but which were groundbreaking at the time, were employed —including unusual
camera angles, smash cuts, extreme close-ups, placing tracking shot rails within the bleachers, and the like.

 The techniques employed are almost universally admired, but the film is controversial due to its political context.

 Nevertheless, the film appears on many lists of the greatest films of all time, including "Time" magazine's "All-Time 100 Movies."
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
Illusions &amp; Mirrors
Illusions & Mirrors is a 2013 short film directed by Iranian-born American artist and filmmaker Shirin Neshat.

 The film, shot in black-and-white, stars Tarek Aylouch, Michael Markiewicz, and the Israeli-born American actress Natalie Portman.

 The film was commissioned by Dior, for which Portman is a spokesmodel, for the Miss Dior Expo at the Grand Palais, Paris.

 Shirin Neshat said that the film is a tribute to the black-and-white silent films made by such surrealist filmmakers as Man Ray, Jean Cocteau, Luis Buñuel, and
Maya Deren.
</item 18>

<item 19>
Baghdad Airport Road
The Baghdad Airport Road is a 12-kilometer (7.5 mi) stretch of highway in Baghdad, Iraq linking the Green Zone, a heavily fortified area at the center of
Baghdad, to Baghdad International Airport (BIAP).

 It also links different parts of Baghdad to the Airport and connects neighboring areas to each other.

 It became prominent after the 2003 invasion of Iraq following its capture by the Coalition Forces.

 Although it was commonly referred to by the military Main Supply Route (MSR) designation "Route Irish", the route from the International Zone to the airport
stretches over two MSRs: Route Aeros, the section leading into and out of the International Zone, and Route Irish, which stretches east from the airport, then
turns south (past the junction with Route Aeros) to a junction with Highway 1 (MSR Tampa).
</item 19>

<item 20>
Shamal Sabri
He has proven himself over and over as an important player in Kurdistan's developing film industry and eventually earned the position of Artistic Director of
Duhok IFF in 2016.

 Shamal is the head of submission committee for films representing Iraq in the Asia Pacific Screen Awards.
</item 20>
=== END ITEM id=1535ff09983f5d08 ===

=== ITEM id=bd6e9a2df073362e ===
Gold sentences and facts:
Sentence 0: `` For What It 's Worth ( Stop , Hey What 's That Sound ) '' ( often referred to as simply `` For What It 's Worth '' ) is a song written by Stephen Stills . It was performed by Buffalo Springfield , recorded on December 5 , 1966 , and released as a single on Atco Records in January 1967 . The single peaked at number seven on the Billboard Hot 100 chart . This song is currently ranked number 63 on Rolling Stone 's list of The 500 Greatest Songs of All Time as well as the eighth best song of 1967 by Acclaimed Music .
  Fact 0.0: 'For What It's Worth (Stop, Hey What's That Sound)' is often referred to as simply 'For What It's Worth'.
  Fact 0.1: 'For What It's Worth' is a song.
  Fact 0.2: 'For What It's Worth' was written by Stephen Stills.
  Fact 0.3: 'For What It's Worth' was performed by Buffalo Springfield.
  Fact 0.4: 'For What It's Worth' was recorded on December 5, 1966.
  Fact 0.5: 'For What It's Worth' was released as a single on Atco Records in January 1967.
  Fact 0.6: The 'For What It's Worth' single peaked at number seven on the Billboard Hot 100 chart.
  Fact 0.7: 'For What It's Worth' is currently ranked number 63 on Rolling Stone's list of The 500 Greatest Songs of All Time.
  Fact 0.8: 'For What It's Worth' is the eighth best song of 1967 according to Acclaimed Music.

Retrieved items:
<item 1>
Closing Time (album)
Jump up ^ `` Tom Waits : Album Guide '' . Rolling Stone . Archived from the original on September 19 , 2011 . Retrieved November 25 , 2015 . Jump up ^ Holden ,
Stephen ( April 26 , 1973 ) . `` Closing Time by Tom Waits Music Reviews '' . Rolling Stone . Retrieved April 23 , 2011 . ^ Jump up to : `` Discography Tom
Waits '' . irish-charts.com . Hung Medien . Retrieved July 26 , 2012 . Jump up ^ Welcome to the Neighborhood -- Meat Loaf at AllMusic . Retrieved July 26 , 2012
. Jump up ^ On the Border -- Eagles at AllMusic . Retrieved July 26 , 2012 . Jump up ^ Pursuit of Happiness -- Beat Farmers at AllMusic . Retrieved July 26 ,
2012 . Jump up ^ Black Music for White People -- Screamin ' Jay Hawkins at AllMusic . Retrieved July 26 , 2012 .
</item 1>

<item 2>
For What It's Worth
Against the background of these civil disturbances , Stills recorded the song on December 5 , 1966 . Production ( edit ) Stills said in an interview that the
name of the song came about when he presented it to the record company executive Ahmet Ertegun who signed Buffalo Springfield to the Atlantic Records - owned
ATCO label . He said : `` I have this song here , for what it 's worth , if you want it . '' Another producer , Charlie Greene , claims that Stills first said
the above sentence to him , but credits Ahmet Ertegun with subtitling the single `` Stop , Hey What 's That Sound '' so that the song would be more easily
recognized . The song was recorded on December 5 , 1966 at Columbia Studios , Hollywood . Tom Dowd claims he mixed the song at Atlantic 's studio in New York ,
though this is disputed by others . He did take part in the production of Cher 's version of the song in 1969. . The song is distinguished with the use of the
guitar harmonics technique and sound . Legacy ( edit ) The song quickly became a well - known protest song .
</item 2>

<item 3>
Let My Love Open the Door
Songfacts.com . Jump up ^ `` Pete Townshend UK charts '' . Official Charts . Jump up ^ `` Pete Townshend US charts '' . Billboard . Jump up ^ Joel Whitburn 's
Top Pop Singles 1955 - 1990 - ISBN 0 - 89820 - 089 - X Jump up ^ Collectionscanada.gc.ca Archived 2016 - 04 - 25 at the Wayback Machine . Jump up ^
Musicoutfitters.com Jump up ^ `` The Covers EP : Various artists : MP3 Downloads '' . Amazon.com . Retrieved 2016 - 10 - 16 . Jump up ^ `` Help us open the door
to better cancer care # LetMyLoveOpenTheDoor '' . Firstcitizens.com . Retrieved 2016 - 10 - 16 . Jump up ^ `` Walmart TV Commercial , ' Christmas Like a Rock
Star ' Song by Pete Townshend '' . Ispot.tv . Retrieved December 6 , 2017 . Jump up ^ `` Leathal Weapon ( TV series ) `` Fools Rush '' Soundtracks ( 2017 ) `` .
</item 3>

<item 4>
For What It's Worth
Released January 1967 Format 7 - inch single Recorded December 5 , 1966 Studio Columbia Studios , Hollywood Genre Folk rock country rock psychedelic rock Length
2 : 37 Label Atco Songwriter ( s ) Stephen Stills Producer ( s ) Charles Greene Brian Stone Buffalo Springfield singles chronology `` Burned '' ( 1966 ) `` For
What It 's Worth '' ( 1967 ) `` Bluebird '' ( 1967 ) `` Burned '' ( 1966 ) `` For What It 's Worth '' ( 1967 ) `` Bluebird '' ( 1967 ) `` For What It 's Worth (
Stop , Hey What 's That Sound ) '' ( often referred to as simply `` For What It 's Worth '' ) is a song written by Stephen Stills . It was performed by Buffalo
Springfield , recorded on December 5 , 1966 , and released as a single on Atco Records in January 1967 . The single peaked at number seven on the Billboard Hot
100 chart .
</item 4>

<item 5>
Closing Time (album)
Critical reaction to Closing Time was positive . The album 's only single , `` Ol ' ' 55 '' , attracted attention due to a cover version by Waits 's more
popular label mates , the Eagles . Other songs from the album were covered by Tim Buckley and Bette Midler . The album was certified Gold in the UK and has
gained a contemporary cult following among rock fans . Since its release , the album has been reissued on LP in 1976 , on CD in 1992 and 1999 , and 180 gram LP
in 2010 . Contents ( hide ) 1 Background 2 Recording 3 Composition 4 Packaging 5 Release 6 Reception 7 Influence 8 Track listing 9 Personnel 9.1 Musicians 9.2
Guest musicians 9.3 Technical personnel 10 Chart positions 11 Certifications 11.1 References 11.2 Bibliography Background ( edit ) The Troubadour was the site
of many early Waits performances Tom Waits began his musical career in 1970 , performing every Monday night at The Troubadour , a venue in Los Angeles ,
California .
</item 5>

<item 6>
For What It's Worth
( Part 2 ) : UNT Digital Library '' ( audio ) . Pop Chronicles . University of North Texas Libraries . ^ Jump up to : `` Sunset Strip Riots Closing of club
ignited the ' Sunset Strip riots ' '' . Los Angeles Times . 2007 - 08 - 05 . Retrieved 2012 - 01 - 16 . Jump up ^ Einarson , John ; Furay , Richie ( 2004 ) .
For What It 's Worth : The Story of Buffalo Springfield . Taylor Trade Publications . p. 127 . ISBN 978 - 0 - 8154 - 1281 - 6 . Jump up ^ Jimmy McDonough ( 2003
) . Shakey : Neil Young 's Biography . Random House . p. 201 . Jump up ^ `` Top 20 Pop Spotlight Cher - For What It 's Worth '' . Billboard . Nielsen Business
Media , Inc. 16 Aug 1969 . Jump up ^ Lustig , Jay ( 18 February 2011 ) .
</item 6>

<item 7>
For What It's Worth
For What It 's Worth - wikipedia For What It 's Worth Jump to : navigation , search This article is about the Stephen Stills song . For other uses , see For
What It 's Worth ( disambiguation ) . `` What 's that sound ? '' redirects here . For the album , see What 's That Sound ? `` For What It 's Worth '' Single by
Buffalo Springfield from the album Buffalo Springfield B - side `` Do I Have to Come Right Out and Say It ? ''
</item 7>

<item 8>
Closing Time (album)
`` Closing Time '' ( instrumental ) 4 : 20 Total length : 45 : 46 Personnel ( edit ) Musicians ( edit ) Tom Waits -- vocals , piano , guitar , harmonium ,
harpsichord , celeste Delbert Bennett -- trumpet Shep Cooke -- guitar , backing vocals on `` Old Shoes ( & Picture Postcards ) '' Peter Klimes -- guitar , pedal
steel guitar on `` Rosie '' Bill Plummer -- double bass John Seiter -- drums ; backing vocals on `` Ol ' 55 '' and `` Rosie '' Guest musicians ( edit ) Arni
Egilsson -- bass guitar on `` Closing Time '' ( Instrumental ) Jesse Ehrlich -- cello on `` Martha '' Tony Terran -- trumpet on `` Closing Time '' (
Instrumental ) Technical personnel ( edit ) Ed Caraeff -- photography Richie Moore -- additional engineering Cal Schenkel -- design , artwork Jerry Yester --
production , engineering Chart positions ( edit ) Chart ( 2000 ) Peak position Irish Albums Chart 29 Certifications ( edit ) Region Certification Certified
units / Sales United Kingdom ( BPI ) Gold 100,000 Summaries shipments figures based on certification alone References ( edit ) Jump up ^ `` Releases '' .
</item 8>

<item 9>
For What It's Worth
Entertainment.time.com . Retrieved 2016 - 09 - 30 . Jump up ^ `` Oui 3 '' . Blair Booth Music . Retrieved 6 April 2016 . Jump up ^ `` Oui 3 '' . Official Charts
. Retrieved 6 April 2016 . Jump up ^ `` EXCLUSIVE ! Haley Reinhart Covering The ' 60s Classic For What It 's Worth Is As Chilling As Our Current Political
Climate ! Listen ! '' . PerezHilton . August 10 , 2017 . Retrieved August 10 , 2017 . External links ( edit ) Reasontorock analysis of song Lyrics of this song
at MetroLyrics Buffalo Springfield Richie Furay Dewey Martin Jim Messina Stephen Stills Neil Young Bruce Palmer Studio albums Buffalo Springfield Buffalo
Springfield Again Last Time Around Compilations and box sets Retrospective : The Best of Buffalo Springfield Buffalo Springfield ( compilation album ) Buffalo
Springfield ( box set ) Songs `` For What It 's Worth '' `` Sit Down , I Think I Love You '' `` Mr.
</item 9>

<item 10>
Stranger Things
Jump up ^ Galbraith , Alex ( June 8 , 2017 ) . `` The ' Stranger Things ' Soundtrack Is Coming Out On A Cassette That Looks Like A Old VHS '' . Uproxx .
Retrieved June 9 , 2017 . Jump up ^ Holub , Christian ( December 6 , 2016 ) . `` Stranger Things soundtracks score Grammy nods '' . Entertainment Weekly .
Retrieved December 11 , 2016 . Jump up ^ Cantrell , Liza ( October 12 , 2017 ) . `` Listen to a New Song From the Stranger Things Season 2 Soundtrack '' . Spin
. Retrieved October 12 , 2017 . Jump up ^ Leight , Elisa ( October 12 , 2017 ) . `` ' Stranger Things ' Previews Season Two Soundtrack With Majestic New Song ''
. Rolling Stone . Retrieved October 12 , 2017 . Jump up ^ de Moraes , Lisa ( January 17 , 2016 ) .
</item 10>
=== END ITEM id=bd6e9a2df073362e ===

=== ITEM id=bffd5ead987d5b4f ===
Gold sentences and facts:
Sentence 0: And There's More is a comedy sketch show starring Jimmy Cricket produced by Central Independent Television for ITV from 1985 till 1988.
  Fact 0.0: And There's More is a comedy sketch show.
  Fact 0.1: And There's More stars Jimmy Cricket.
  Fact 0.2: And There's More was produced by Central Independent Television.
  Fact 0.3: And There's More was produced for ITV.
  Fact 0.4: And There's More was produced from 1985 till 1988.
Sentence 1:  He currently lives with his family in Rochdale, North West England.
  Fact 1.0: The person described in this passage currently lives with his family in Rochdale, North West England.
  Fact 1.1: The person described in this passage currently lives in Rochdale.
  Fact 1.2: Rochdale is in North West England.

Retrieved items:
<item 1>
Standard Star Building
The Standard Star Building is a historic commercial structure located in the Downtown section of New Rochelle, Westchester County, New York.

 The building, designed by architect Lawrence J. Barnard, was completed in 1924 and is an architecturally significant example of the Italian Renaissance style
in New Rochelle.

 Although it has been altered, these changes occurred only on the Le Count Place façade and the interior of the building.

 The original Standard Star building exterior remains largely unchanged.

 It is further historically significant for its association with a long-published New Rochelle newspaper covering life in New Rochelle.
</item 1>

<item 2>
Hotel Kenmore Hall
Hotel Kenmore Hall is a 22-story single room occupancy hotel located at 145 East 23rd Street in the Gramercy section of Manhattan, designed by architect Maurice
Deutsch and constructed in 1927.

 Author Nathanael West lived and worked at the hotel as a night manager in the early years after the hotel opened; one of West's real-life experiences at the
hotel inspired the incident between Romola Martin and Homer Simpson that would later appear in "The Day of the Locust" (1939).

 West allowed friends like Edmund Wilson, Erskine Caldwell, S. J. Perelman and Maxwell Bodenheim free room and meals.

 Dashiell Hammett finished "The Maltese Falcon" here
</item 2>

<item 3>
Live in Old Smokey
Live in Old Smokey is a live CD by English singer/songwriter Linda Lewis recorded at Ronnie Scott's in London and issued in 2006.
</item 3>

<item 4>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 4>

<item 5>
John Garabedian
John H. Garabedian is an American radio personality and disc jockey born on December 20, 1941 (age 75).

 He is best known as the creator and former long-time host of "Open House Party".

 He has been involved in Massachusetts radio and television stations for over fifty years.

 Garabedian currently owns three homes, all in New England: one in Southborough, Massachusetts, another on Cape Cod, and a cabin-like home in Cabot, Vermont.
</item 5>

<item 6>
Rubin Schron
Other buildings he owns include the Monterey, a 521-unit rental multifamily building on Manhattan's Upper East Side; over the decades, Schron has also amassed a
portfolio of Mitchell-Lama apartment buildings whose values have been skyrocketing to record values, after reverting to market rates when government subsidies
expired.

 In 2007, he sold nearly 4,000 units of former Mitchell-Lama properties in five complexes in Harlem and on Roosevelt Island for $940 million.

 Schron, who practices Orthodox Judaism, has eight children and 50 grandchildren.

 He and his family have lived in the same single-family home in Brooklyn for many decades.
</item 6>

<item 7>
Anastasia Horne
Anastasia Nicole "Ana" Horne (born August 5, 1978 in Claremont, California) is a former American actress and singer who has appeared on television and in the
theater.

 Her last television role was "Lori" on the MTV series "Undressed" in 2000.

 She also starred as "Lark Madison-Scanlon" on the daytime soap opera "Port Charles" from 1997 to 1999.

 As a teenager, she was cast as "Ana" on the long-running NBC/The Disney Channel series "Kids Incorporated" from 1984, to 1985, and 1991 to the end of the
series in 1994.
</item 7>

<item 8>
Big Wilson
Big Wilson (born Malcolm John Wilson, Jr.; October 3, 1924 – October 5, 1989) was an American radio personality.

 He worked as a disc jockey at WNBC AM in New York City from the early 1960s until 1974 and moved to Miami in 1975 where he worked for WIOD and WCIX-TV.

 He was one of the last two hosts of the NBC network program Monitor.

 Prior to moving to NYC, Wilson and his wife Jody lived in a riverfront home in Rocky River, Ohio.

 He commuted to Cleveland where he was the leading radio personality for some years.

 Tim Conway and other well-known persons visited their home.
</item 8>

<item 9>
Clermont, Iowa
Clermont is a city in Fayette County, Iowa, United States.

 The population was 632 at the 2010 census.

 Clermont is home to Montauk, the mansion of former Iowa governor William Larrabee, along with much historic architecture.

 Scenes for the movie "The Straight Story" were filmed here.
</item 9>

<item 10>
Graph query row:
person: James Mulgrew
town: Rochdale
kind: None
country: None
</item 10>

<item 11>
Bob Thomas (actor)
Bob Thomas (born March 1, 1954 in Appalachia, Virginia ) is a radio personality, actor, and writer.

 He was one of the top radio announcers in Knoxville, Tennessee for 25 years.

 As an actor, he has appeared in many films and hundreds of commercials.

 He wrote two episodes of the popular TV show "Lizzie McGuire".

 In 2004, his voice was heard as "Slammin' Sammy" in the film "Friday Night Lights".
</item 11>

<item 12>
Tiffany Theater
The Tiffany Theater was the first theater located on the Sunset Strip in West Hollywood, California.

 Located just west of La Cienega, it stood between the Playboy Club and Dino’s Lodge restaurant.

 Before being converted from the Mary Webb Davis Modeling School office at 8532 W. Sunset Blvd to a movie theater, the building had been seen in the 1958-1964
television series "77 Sunset Strip" as the office for detectives Efrem Zimbalist, Jr.

, Roger Smith, and Edd Byrnes.
</item 12>

<item 13>
Terry Ray (actor)
Terry Ray (born February 12, 1961) is an American actor, screenwriter, and producer.

 Some of his work includes "Gaydar" and "Cost of Living" (2009).

 Ray is the creator and writer of "here!

 TV"'s sitcom "From Here on OUT", the first original gay sitcom created by a gay network.

 Terry stars in the sitcom, along with Juliet Mills, Suzanne Whang and T.J. Hoban.

<br><br>Terry Ray's 1987 appearance on Scrabble (game show) is noted as number 3 in the "10 Great Gay Moments in Game Show History", after Charles Nelson Reilly
and Paul Lynde.

 In the same appearance, Terry was also named as one of the "5 Weirdest Game Show Contestants Ever", by Movieline.

<br><br>Terry’s first professional writing job was the stage performance “Hollywood Goes Classical" at the venerable Dorothy Chandler Pavilion starring Mickey
Rooney, Michael York, Dean Jones, Rhonda Fleming and several other classic film stars.
</item 13>

<item 14>
Amy O'Neill
Amy O'Neill (born July 8, 1971) is an American performer and former actress.

 After appearing in several sitcoms and starring as Molly Stark on "The Young and the Restless" in 1986, she was cast in her notable role as Amy Szalinski in
the 1989 Disney film, "Honey, I Shrunk the Kids", for which she was nominated for a Young Artist Award.

 She reprised her role as Amy Szalinski in the 1992 sequel, "Honey, I Blew Up the Kid" and appeared as Lisa Barnes in "Where's Rodney?

".
</item 14>

<item 15>
Mazzy Star
Mazzy Star is an American alternative rock band formed in Santa Monica, California, in 1989 from the group Opal, a collaboration of guitarist David Roback and
bassist Kendra Smith.

 Roback's friend Hope Sandoval became the group's vocalist when Smith left the band.
</item 15>

<item 16>
Zachary Throne
As a singer, Zachary has sung on many TV and radio jingles.

 He provided the singing voice for the character, "Mark Winkle" on the television series, "California Dreams" as well as the singing voice for the character,
"Greg Brady" in the films, "The Brady Bunch Movie" and "A Very Brady Sequel".

 Currently, he resides in Las Vegas, Nevada where he performs in many shows.

 From 2012-2014, he was the lead singer/lead guitar player/bass player for the Sin City Sinners, a group that also featured former Faster Pussycat guitarist and
co-founder Brent Muscat as well as Slash bass player, Todd Kerns.

 .

 With the group, he recorded two albums, "DIVEBAR Days Revisited" and "A Sinners Christmas 2", both released in 2013.
</item 16>

<item 17>
And There's More
And There's More is a comedy sketch show starring Jimmy Cricket produced by Central Independent Television for ITV from 1985 till 1988.
</item 17>

<item 18>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 18>

<item 19>
Mayor of the Sunset Strip
Mayor of the Sunset Strip is a 2003 documentary film on the life of Rodney Bingenheimer directed by George Hickenlooper, and produced by Chris Carter.

 In 2011, Craig Hlavaty of the "Houston Press" named "Mayor of the Sunset Strip" at number eight on the paper's list of "The 31 Best Music Documentaries of All
Time".

 The film won the Best Documentary Feature at the 2004 Santa Barbara International Film Festival.
</item 19>

<item 20>
Sheila Levine Is Dead and Living in New York
Sheila Levine Is Dead and Living in New York is a 1975 film directed by Sidney J. Furie, about a shy young woman who moves to New York City and falls in love
with the boyfriend of her extroverted roommate.

 The film was co-written by Kenny Solms and Gail Parent, and based on her novel.

 The film was shot on location in New York City.
</item 20>
=== END ITEM id=bffd5ead987d5b4f ===

=== ITEM id=beacbd8d172d51aa ===
Gold sentences and facts:
Sentence 0: Giovanni "Tinto" Brass (born 26 March 1933) is an Italian filmmaker.
  Fact 0.0: Giovanni 'Tinto' Brass was born on 26 March 1933.
  Fact 0.1: Giovanni 'Tinto' Brass is an Italian filmmaker.
Sentence 1: Baltasar Kormákur Samper (born 27 February 1966) is an Icelandic actor, theater and film director, and film producer.
  Fact 1.0: Baltasar Kormakur Samper was born on 27 February 1966.
  Fact 1.1: Baltasar Kormakur Samper is an Icelandic actor.
  Fact 1.2: Baltasar Kormakur Samper is an Icelandic theater director.
  Fact 1.3: Baltasar Kormakur Samper is an Icelandic film director.
  Fact 1.4: Baltasar Kormakur Samper is an Icelandic film producer.

Retrieved items:
<item 1>
Baltasar Kormákur
Baltasar Kormákur Samper (born 27 February 1966) is an Icelandic actor, theater and film director, and film producer.

 He is best known for directing the films "101 Reykjavík", "Hafið", "A Little Trip to Heaven" (starring Julia Stiles and Forest Whitaker), a film based on the
book "Mýrin" "(Jar City)" by Arnaldur Indriðason, "Contraband", "2 Guns" (starring Mark Wahlberg and Denzel Washington) and "Everest".

 His father is the Spanish painter Baltasar Samper and actor Baltasar Breki Samper is his son.
</item 1>

<item 2>
Gaahl
Kristian Eivind Espedal (born 7 August 1975), better known by his stage name Gaahl, is a Norwegian vocalist and artist.

 He is best known as the former frontman of Norwegian black metal band Gorgoroth.

 He is also the founder and frontman of Trelldom and Gaahlskagg.

 Since leaving Gorgoroth he has been involved with God Seed, Wardruna, and Gaahls Wyrd.

 He was the focus of the documentary "True Norwegian Black Metal" and also appeared in the film "Flukt".
</item 2>

<item 3>
Stjórnin
Stjórnin comprised two singers, Grétar Örvarsson, born July 11, 1959 and Sigríður Beinteinsdóttir, born July 24, 1962.

 Together they represented Iceland at the Eurovision Song Contest 1990 held in Zagreb.

 Their entry, "Eitt lag enn" was placed fourth out of 22 songs.

 Both singers were later members of another Eurovision group Heart 2 Heart who represented Iceland in 1992 with the song "Nei eða já".

 This entry was placed seventh out of 23 in Malmö.
</item 3>

<item 4>
Fermo posta Tinto Brass
Fermo posta Tinto Brass is a 1995 Italian comedy film-erotic film directed by Tinto Brass and set in vignettes.
</item 4>

<item 5>
Stefan Ruzowitzky
Stefan Ruzowitzky (born 25 December 1961) is an Austrian film director and screenwriter.
</item 5>

<item 6>
Tinto Brass
Giovanni "Tinto" Brass (born 26 March 1933) is an Italian filmmaker.

 In the 1960s and 1970s, he directed many critically acclaimed avant-garde films of various genres.

 Today, he is mainly known for his later work in the erotic genre, with films such as "Caligula", "Così fan tutte" (released under the English title "All Ladies
Do It"), "Paprika", "Monella" ("Frivolous Lola") and "Trasgredire".
</item 6>

<item 7>
Devid Striesow
Devid Striesow (born 1 October 1973 in Bergen auf Rügen) is a German actor.

 He starred as "Sturmbannführer Herzog" (Bernhard Krüger) in Stefan Ruzowitzky's 2007 film "The Counterfeiters", which was awarded the Academy Award for Best
Foreign Language Film for that year.
</item 7>

<item 8>
Traceroute (film)
Traceroute is a 2016 Austrian/American documentary film directed by Johannes Grenzfurthner.

 The autobiographical documentary and road movie deals with the history, politics and impact of nerd culture.

 Grenzfurthner calls his film a "personal journey into the uncharted depths of nerd culture, a realm full of dangers, creatures and more or less precarious
working conditions", an attempt to "chase the ghosts of nerddom's past, present and future."

 The film was co-produced by art group monochrom and Reisenbauer Film.

 It features music by Kasson Crooker, Hans Nieswandt, and many others.
</item 8>

<item 9>
Henrik Dorsin
Per "Henrik" Dorsin (born 20 November 1977) is a Swedish actor, comedian, singer and revue-artist.

 Dorsin started his career as an extra in the 1995 film Vinterviken.

 He started his television career in the satire-show Detta har hänt in 1998.

 He then worked as a revue-artist and dramatist, he produced the revue Slängar av sleven, and has participated in shows with the theater group Stockholms
blodbad.

 He also worked with the SVT entertainment show Säpop, and he has been part of the TV4 comedy show "Parlamentet".

 In 2007 he won the Karamelodiktstipendiet by Povel Ramel.

 In 2014 Dorsin toured with the comedy play "Henrik Dorsin - näktergalen från Holavedsvägen".

 And since 2014 Dorsin runs the theater Scalateatern in Stockholm.
</item 9>

<item 10>
Baltasar Breki Samper
Baltasar Breki Samper (born 22 July 1989), sometimes referred to as Baltasar Breki Baltasarsson, is an Icelandic actor.

 He is the son of Icelandic director Baltasar Kormákur.

 Before graduating from the Icelandic Academy of the Arts in 2015 Samper helped his father on several films as second assistant director.

 He is known for his role as Hjörtur in the Icelandic TV series "Trapped".
</item 10>

<item 11>
Mauritz Stiller
Mauritz Stiller (17 July 1883 – 18 November 1928) was a Finnish-Swedish film director, best known for discovering Greta Garbo and bringing her to America.
</item 11>

<item 12>
Dropout (1970 film)
Dropout is a 1970 Italian romantic drama directed by Tinto Brass.

 It stars real-life couple, Franco Nero and Vanessa Redgrave.

 They also worked with Brass a year later on the drama, "La vacanza".

 "Dropout" was released in France on December 18, 1970, followed by a theatrical release in Italy on February 22, 1971.
</item 12>

<item 13>
Cinema of Uruguay
The cinema of Uruguay has a role in the culture of Uruguay and is a part of Latin American cinema.

 Since the late 1990s, the Uruguayan cinema undergoes a process of evolution, during which its films have received positive reviews and been internationally
recognized.

 Over 120 films, fictions and non-fictions, have been produced since then.
</item 13>

<item 14>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 14>

<item 15>
John Steiner
He found himself in demand in Italy and moved there, appearing in a great number of Italian exploitation and B-films including police actioners ("Violent
Rome"), westerns ("Mannaja"), war films ("The Last Hunter"), nazisploitation ("Deported Women of the SS Special Section"), sci-fi adventure films ("Yor, the
Hunter from the Future"), and horror films, such as Mario Bava's "Shock", Dario Argento's "Tenebrae", and Ruggero Deodato's "Body Count".

 He also became a favourite of famed Italian filmmaker Tinto Brass, featuring in "Salon Kitty", the infamous "Caligula", "Action", and "Paprika".
</item 15>

<item 16>
Danny Boyle
Danny Boyle (born 20 October 1956) is an English director, producer, screenwriter and theatre director, known for his work on films including "Shallow Grave",
"Trainspotting", "The Beach", "28 Days Later", "Sunshine", "Slumdog Millionaire", "127 Hours", and "Steve Jobs".

 His debut film "Shallow Grave" won the BAFTA Award for Best British Film.

 Boyle's 2008 film "Slumdog Millionaire" was nominated for ten Academy Awards and won eight, including the Academy Award for Best Director.

 He also won the Golden Globe and BAFTA Award for Best Director.

 Boyle was presented with the Extraordinary Contribution to Filmmaking Award at the 2008 Austin Film Festival, where he also introduced that year's AFF Audience
Award Winner "Slumdog Millionaire".
</item 16>

<item 17>
Contraband (2012 film)
Contraband is a 2012 American crime thriller film directed by Baltasar Kormákur, starring Mark Wahlberg, Kate Beckinsale, Ben Foster, Caleb Landry Jones,
Giovanni Ribisi, Lukas Haas, Diego Luna and J. K. Simmons.

 The film is a remake of the 2008 Icelandic film "Reykjavík-Rotterdam" which Baltasar Kormákur starred in.

 It was released on January 13, 2012 in the United States by Universal Pictures.
</item 17>

<item 18>
The Counterfeiters (2007 film)
The Counterfeiters (German: "Die Fälscher" ) is a 2007 Austrian-German drama film written and directed by Stefan Ruzowitzky.

 It fictionalizes Operation Bernhard, a secret plan by Nazi Germany during World War II to destabilize the United Kingdom by flooding its economy with forged
Bank of England pound notes.

 The film centres on a Jewish counterfeiter, Salomon 'Sally' Sorowitsch, who is coerced into assisting the operation at the Sachsenhausen concentration camp.
</item 18>

<item 19>
Trasgredire
Trasgredire (Transgressing or Cheeky) is a 2000 sex comedy directed by Tinto Brass, with Yuliya Mayarchuk in the lead role.

 Certain parallelisms are drawn between "Nerosubianco" (1969), another Tinto Brass film set in London.
</item 19>

<item 20>
Takeshi Fukunaga
Takeshi Fukunaga is a Japanese filmmaker based in New York.

 His first feature film, "Out of My Hand" (2015) premiered in the Panorama section at the 65th Berlin International Film Festival and won the Top Prize at the
2015 Los Angeles Film Festival.

 The film was later released worldwide through Ava DuVernay’s distribution company, ARRAY.

 Takeshi was nominated for the John Cassavetes Award at the 2016 Independent Spirit Awards.

 In 2017, he was selected for The Residence by Cannes Film Festival's Cinéfondation to develop his second feature film.
</item 20>
=== END ITEM id=beacbd8d172d51aa ===

=== ITEM id=aa9d2871e2377748 ===
Gold sentences and facts:
Sentence 0: Ballets by Pyotr Ilyich Tchaikovsky Swan Lake ( 1876 ) Sleeping Beauty ( 1889 ) The Nutcracker ( 1892 ) List of all compositions
  Fact 0.0: The list is titled Ballets by Pyotr Ilyich Tchaikovsky.
  Fact 0.1: Swan Lake, a ballet by Pyotr Ilyich Tchaikovsky, is dated 1876.
  Fact 0.2: Sleeping Beauty, a ballet by Pyotr Ilyich Tchaikovsky, is dated 1889.
  Fact 0.3: The Nutcracker, a ballet by Pyotr Ilyich Tchaikovsky, is dated 1892.
  Fact 0.4: The text contains the label "List of all compositions".

Retrieved items:
<item 1>
The Sleeping Beauty (ballet)
The Oprichnik Vakula the Smith Eugene Onegin The Maid of Orleans Mazepa ( or Mazeppa ) Cherevichki The Enchantress The Queen of Spades Iolanta Ballets Swan Lake
The Sleeping Beauty The Nutcracker Symphonies No. 1 in G minor ( `` Winter Daydreams '' ) No. 2 in C minor ( `` Little Russian '' ) No. 3 in D major ( `` Polish
'' ) No. 4 in F minor Symphony in B minor ( `` Manfred '' ) No. 5 in E minor No. 6 in B minor ( `` Pathétique '' ) No. 7 in E ♭ major ( unfinished ) Concertante
Piano Concerto No. 1 in B ♭ minor Piano Concerto No. 2 in G major Piano Concerto No.
</item 1>

<item 2>
The Sleeping Beauty (ballet)
He died in 1893 . By 1903 , The Sleeping Beauty was the second most popular ballet in the repertory of the Imperial Ballet ( the Petipa / Pugni The Pharaoh 's
Daughter was first ) , having been performed 200 times in only 10 years . Original cast members costumed for Act I . At center is Carlotta Brianza as Aurora .
Mariinsky Theatre , St. Petersburg , 1890 A production mounted at the La Scala in Milan did not arouse much interest and it was not until 1921 that , in London
, the ballet finally gained wide acclaim and eventually a permanent place in the classical repertoire . In 1999 , the Mariinsky Ballet reconstructed the
original 1899 production , including reproductions of the original sets and costumes . Although the 1951 Kirov production by Konstantin Sergeyev is available on
DVD / Video , the 1999 `` authentic '' version is only available in short excerpts as of 2007 . The Sleeping Beauty is Tchaikovsky 's longest ballet , lasting
nearly four hours at full length - counting the intermissions .
</item 2>

<item 3>
The Sleeping Beauty (ballet)
With subtitles in Esperanto . Solo of Prince Désiré from Pas de deux ( Act 3 ) danced by Rudolf Nureyev ( from YouTube ) Scores ( edit ) Sleeping Beauty :
Scores at the International Music Score Library Project ( IMSLP ) History ( edit ) Tchaikovsky Research Ballets by Pyotr Ilyich Tchaikovsky Swan Lake , Op. 20
Sleeping Beauty , Op. 66 The Nutcracker , Op. 71 List of compositions by Pyotr Ilyich Tchaikovsky The ballets and * revivals of Marius Petipa in Russia 1847 --
59 Paquita ( * 1847 , * 1881 ) Le Diable amoureux ( as `` Satanella '' ) ( * 1848 ) Leda , the Swiss Milkmaid ( 1849 ) Giselle ( * 1850 , * 1884 , * 1899 , *
1903 ) The Star of Granada ( 1855 ) The Rose , the Violet , and the Butterfly ( 1857 ) Le Corsaire ( * 1858 , * 1863 , * 1868 ,
</item 3>

<item 4>
The Sleeping Beauty (ballet)
2 in C ♯ minor Grand Piano Sonata in G major Portrayals Tchaikovsky ( 1969 film ) Music competitions International Tchaikovsky Competition International
Tchaikovsky Competition for Young Musicians Related articles Antonina Miliukova Belyayev circle Death Modest Ilyich Tchaikovsky Musical style Nadezhda von Meck
Pyotr Ilyich Tchaikovsky in popular media Symphonies by Pyotr Ilyich Tchaikovsky Tchaikovsky State House - Museum The Five Vladimir Davydov Book : Pyotr Ilyich
Tchaikovsky List of compositions by Pyotr Ilyich Tchaikovsky Category : Pyotr Ilyich Tchaikovsky `` Sleeping Beauty '' / `` Little Briar Rose '' by Charles
Perrault and the Brothers Grimm Theatre La Belle au Bois Dormant ( opera ) The Sleeping Beauty ( ballet ) Variants Sun , Moon ,
</item 4>

<item 5>
The Sleeping Beauty (ballet)
The Sleeping Beauty ( ballet ) - wikipedia The Sleeping Beauty ( ballet ) Jump to : navigation , search Ballets by Pyotr Ilyich Tchaikovsky Swan Lake ( 1876 )
Sleeping Beauty ( 1889 ) The Nutcracker ( 1892 ) List of all compositions The Sleeping Beauty ( Russian : Спящая красавица / Spyashchaya krasavitsa ) is a
ballet in a prologue and three acts , first performed in 1890 . The music was composed by Pyotr Ilyich Tchaikovsky ( his opus 66 ) . The score was completed in
1889 , and is the second of his three ballets . The original scenario was conceived by Ivan Vsevolozhsky , and is based on Charles Perrault 's La Belle au bois
dormant . The choreographer of the original production was Marius Petipa . The premiere performance took place at the Mariinsky Theatre in St. Petersburg on
January 15 , 1890 . The work has become one of the classical repertoire 's most famous ballets .
</item 5>

<item 6>
The Sleeping Beauty (ballet)
19 , as no. 18 was cut in the original production No. 18 Entr'acte symphonique ( solo for violin with light orchestral accompaniment , composed for Leopold Auer
, cut from the original production ) Scene II -- Le château de la belle au bois dormant No. 19 Scène du château de sommeil No. 20 Scène et final -- Le réveil
d'Aurore The Bluebird and Princess Florina ( Valeri Panov and Natalia Makarova ) from the 1964 Russian motion picture featuring artists of the Kirov Ballet .
Act III -- Les Noces de Désiré et d'Aurore No. 21 Marche No. 22 Grand polonaise dansée ( a.k.a. The Procession of the Fairy Tales ) Grand divertissement -- No.
23 Pas de quatre a . Entrée b . Variation de la fée - Or ( transferred by Petipa to Act II as a variation for Carlotta Brianza in the original production ) c .
</item 6>

<item 7>
The Sleeping Beauty (ballet)
References ( edit ) Jump up ^ Roger Fiske ( 1973 ) : Eulenberg Edition , Foreword to the complete score of the ballet : `` On 2 Feb 1939 Sadler 's Wells
presented the ballet in London with Margot Fonteyn in the title role ... This was the first successful production outside Russia , and it led to The Sleeping
Beauty becoming extremely popular in all countries where classical ballet is cultivated ... The way in which he developed his themes and the lavish originality
with which he scored the music raised his ballets far above those his predecessors had composed . '' Jump up ^ `` The Sleeping Beauty '' . Collections Online .
Royal Opera House . Retrieved 9 April 2016 . Jump up ^ `` Review / Ballet ; San Francisco ' Sleeping Beauty ' Underlines Russian Influences '' . Retrieved
November 27 , 2013 . New York Times / Anna Kisselgoff , March 20 , 1990 ^ Jump up to : Brillarelli , Livia ( 1995 ) . Cecchetti A Ballet Dynasty . Toronto :
Dance Collection Danse Educational Publications . p. 31 .
</item 7>

<item 8>
The Sleeping Beauty (ballet)
1968 , London , with the London Festival Ballet at the Royal Festival Hall 1990 , San Francisco , with San Francisco Ballet as choreographed by Helgi Tómasson
in tribute to Tchaikovsky , and with a focus on maintaining the Russian - French connection 1992 , Basel Theater Basel reworked by Youri Vámos with new
narrative involving the life of Anna Anderson and her claim to be Grand Duchess Anastasia . The order of musical numbers has been slightly changed , some
numbers omitted with other music by Tchaikovsky added and major set pieces of Petipa 's choreography retained , but now placed in different narrative context -
often performed as Anderson 's `` memories '' . This version has been performed by a number of central European ballet companies over the past two decades .
</item 8>

<item 9>
The Sleeping Beauty (ballet)
Toronto : Dance Collection Danse Educational Publications . p. 31 . Jump up ^ Lawrence & Elizabeth Hanson , Tchaikovsky page 269 Cassell London 1965 Jump up ^
`` US Patent and Trademark Office -- Princess Aurora trademark status '' . Retrieved March 26 , 2010 . Jump up ^ `` An Attempt To Stop The Disney Machine '' .
Retrieved March 26 , 2010 . Deadline Hollywood / Niki Finke , May 1 , 2009 External links ( edit ) Wikimedia Commons has media related to The Sleeping Beauty .
Video samples ( edit ) The Sleeping Beauty - Choreography by Rudolf Nureyev The Ballet Soloist ( aka Russian Ballerina ) -- 1947 Soviet musical film with scenes
from Tchaikovsky 's Swan Lake and The Sleeping Beauty . With subtitles in Esperanto .
</item 9>

<item 10>
The Sleeping Beauty (ballet)
The work has become one of the classical repertoire 's most famous ballets . Contents ( hide ) 1 History 1.1 Composition history 1.2 Performance history 2 Roles
and original cast 3 Instrumentation 4 Roles 5 Synopsis 6 Structure 7 Versions by other hands 7.1 Piano arrangements 7.2 Aurora 's Wedding by Sergei Diaghilev 8
Trademark controversy 9 References 10 External links 10.1 Video samples 10.2 Scores 10.3 History History ( edit ) Composition history ( edit ) Tchaikovsky was
approached by the Director of the Imperial Theatres in St. Petersburg , Ivan Vsevolozhsky on 25 May 1888 about a possible ballet adaptation on the subject of
the story of Undine . It was later decided that Charles Perrault 's La Belle au bois dormant would be the story for which Tchaikovsky would compose the music
for the ballet . Tchaikovsky did not hesitate to accept the commission , although he was aware that his only previous ballet , Swan Lake , met with little
enthusiasm at that stage of his career .
</item 10>

<item 11>
The Sleeping Beauty (ballet)
Without intermissions ( as it appears on several CD sets ) , it lasts nearly three hours . It is nearly always cut . At the premiere , Tsar Alexander III
summoned Tchaikovsky to the imperial box . The Tsar made the simple remark ' Very nice , ' which seemed to have irritated Tchaikovsky , who had likely expected
a more favorable response . Instrumentation ( edit ) Strings : Violins I , Violins II , Violas , Cellos , Double Basses Woodwinds : Piccolo , 2 Flutes , 2 Oboes
, Cor Anglais , 2 Clarinets ( B ♭ , A ) , 2 Bassoons Brass : 4 Horns ( F ) , 2 Cornets ( B ♭ , A ) , 2 Trumpets ( B ♭ , A ) , 3 Trombones , Tuba Percussion :
Timpani , Triangle , Tambourine , Side Drum , Cymbals , Bass Drum , Tam - tam , Glockenspiel Other : 2 Harps , Piano Roles ( edit ) The Royal Court : King
Florestan XXIV Queen , his wife Princess Aurora , the Sleeping Beauty ,
</item 11>

<item 12>
The Sleeping Beauty (ballet)
* 1896 ) 1880 -- 99 La Fille du Danube ( * 1880 ) Zoraiya ( 1881 ) La Vivandière ( as `` Markitenka '' ) ( * 1881 ) Pâquerette ( * 1882 ) The Night and the Day
( 1883 ) Pygmalion ( 1883 ) Coppélia ( * 1884 ) Giselle ( * 1884 , 1899 , 1903 ) Le Diable à Quatre ( as `` The Willful Wife '' ) ( * 1885 ) La Fille Mal Gardée
( * 1885 ) The Magic Pills ( 1886 ) The King 's Command ( 1886 , * 1887 , * 1900 ) La Esmeralda ( * 1886 , * 1899 ) The Sacrifices to Cupid ( 1886 ) * Fiametta
( 1887 ) The Vestal ( 1888 ) The Talisman ( 1889 , * 1895 ) The Enchanted Forest ( * 1889 ) The Caprices of a Butterfly ( 1889 , *
</item 12>

<item 13>
The Sleeping Beauty (ballet)
The selections in this version are listed as follows : Introduction ( Prologue ) Polacca ( Act 3 ) Pas de Six ( Prologue ) Scene ; Danse des Duchesses ; Danse
des Marquises ( Act 2 ) Farandole ; Danse - Tempo di Mazurka ( Act 2 ) Pas de Quatre ( Act 3 ) Pas de Charactere - Chaperone Rouge et le Loup ( Act 3 ) Pas de
Quatre ( Act 3 ) Coda - les trois Ivans ( Act 3 ) Pas de Deux ( Act 3 ) Finale - Tempo di Mazurka ; Apothéose ( Act 3 ) Trademark controversy ( edit ) The Walt
Disney Company has registered a trademark with the US Patent and Trademark Office , filed 13 March 2007 , for the name `` Princess Aurora '' that covers
production and distribution of motion picture films ; production of television programs ; production of sound and video recordings . Some suggest that this may
limit the ability to perform this ballet , from which Disney acquired some of the music for its animated 1959 film Sleeping Beauty .
</item 13>

<item 14>
The Sleeping Beauty (ballet)
1 in D major String Quartet No. 2 in F major String Quartet No. 3 in E ♭ minor Souvenir d'un lieu cher Piano Trio in A minor String Sextet in D minor ( Souvenir
de Florence ) Piano music Scherzo à la russe Souvenir de Hapsal The Seasons ( Les saisons ) Piano Sonata No.
</item 14>

<item 15>
The Sleeping Beauty (ballet)
The ballet scenario that Tchaikovsky worked on was based on the Brothers Grimm 's version of Perrault 's work entitled ' Dornröschen ' . In that version , the
Princess 's parents ( the King and the Queen ) survived the 100 - year sleep to celebrate the Princess 's wedding to the Prince . However , Vsevolozhsky
incorporated Perrault 's other characters from his stories into the ballet , such as Puss in Boots , Little Red Riding Hood , Cinderella , Bluebird , Bluebeard
, Ricky of the Tuft and Tom Thumb . Other French fairy tale characters to be featured are Beauty and the Beast , Pretty Goldilocks and The White Cat .
Regardless , Tchaikovsky was happy to inform the Director of the Imperial Theatre that he had great pleasure studying the work and had come away with adequate
inspiration to do it justice . The choreographer was Marius Petipa , ballet master of the Imperial Ballet , who wrote a very detailed list of instructions as to
the musical requirements .
</item 15>

<item 16>
The Sleeping Beauty (ballet)
2 in G major Piano Concerto No. 3 in E ♭ major Concert Fantasia Andante and Finale Sérénade mélancolique Valse - Scherzo Violin Concerto in D major Variations
on a Rococo Theme Pezzo capriccioso Cello Concerto Orchestral works Romeo and Juliet The Tempest Hamlet Capriccio Italien Francesca da Rimini The Storm Fatum
The Voyevoda 1812 Overture Marche slave Festival Overture on the Danish National Anthem Festival Coronation March Orchestral Suite No. 1 in D minor Orchestral
Suite No. 2 in C major Orchestral Suite No. 3 in G major Orchestral Suite No. 4 in G major ( `` Mozartiana '' ) Serenade for Strings Vocal music Liturgy of St
John Chrysostom All - Night Vigil Moscow Six Romances ( Op. 38 ) Chamber music Quartet Movement in B ♭ major String Quartet No. 1 in D major String Quartet No.
2 in F major String Quartet No.
</item 16>

<item 17>
The Sleeping Beauty (ballet)
* 1895 ) The Sleeping Beauty ( 1890 ) Nénuphar ( 1890 ) Kalkabrino ( 1891 ) A Fairy Tale ( 1891 ) La Sylphide ( * 1892 ) The Nutcracker ( 1892 ) Cinderella (
1893 ) The Awakening of Flora ( 1894 ) Swan Lake ( * 1895 ) The Little Humpbacked Horse ( as `` The Tsar Maiden '' ) ( * 1895 ) The Calvary Halt ( 1896 ) The
Pearl ( 1896 ) Bluebeard ( 1896 ) Raymonda ( 1898 ) 1900 -- 03 Les Ruses d'Amour or The Trial of Damis ( 1900 ) The Seasons ( 1900 ) Harlequinade ( 1900 ) The
Heart of the Marquis ( 1902 ) The Magic Mirror ( 1903 ) The Romance of the Rosebud and the Butterfly ( never presented ) Pyotr Ilyich Tchaikovsky Operas The
Voyevoda Undina The Oprichnik Vakula the Smith Eugene Onegin The Maid of Orleans Mazepa
</item 17>

<item 18>
The Sleeping Beauty (ballet)
This version has been performed by a number of central European ballet companies over the past two decades . Roles and original cast ( edit ) Role Mariinsky
1890 Bolshoi 1899 King Florestan Feliks Krzesiński ( Mathilde Kschessinska 's father ) Queen Giuseppina Cecchetti Princess Aurora , the Sleeping Beauty Carlotta
Brianza Lyubov Roslavleva Lilac Fairy Marie Petipa M. Grachevskaya Carabosse Enrico Cecchetti Vasiliy Geltser Prince Désiré Pavel Gerdt Ivan Khlyustin Bluebird
Enrico Cecchetti Princess Florine Varvara Nikitina The ballet 's premiere received more favorable accolades than Swan Lake from the press but Tchaikovsky never
had the luxury of being able to witness his work become an instant success in theatres outside of Russia . He died in 1893 .
</item 18>

<item 19>
The Sleeping Beauty (ballet)
* 1863 , * 1868 , * 1885 , * 1899 ) A Marriage During the Regency ( 1858 ) The Parisian Market ( 1859 , * 1861 ) 1860 -- 79 The Blue Dahlia ( 1860 , * 1875 )
Terpsichore ( 1861 ) The Pharaoh 's Daughter ( 1862 , * 1885 , * 1898 ) The Beauty of Lebanon ( 1863 ) The Traveling Dancer ( 1864 ) Florida ( 1866 ) Titania (
1866 ) Faust ( * 1867 ) The Benevolent Cupid ( 1868 ) The Slave ( 1868 ) Le Roi Candaule ( 1868 , * 1891 , * 1903 ) Don Quixote ( 1869 ,
</item 19>

<item 20>
The Sleeping Beauty (ballet)
* 1891 , * 1903 ) Don Quixote ( 1869 , * 1871 ) Trilby ( 1870 ) Catarina ( * 1870 ) The Two Stars ( 1871 ) La Péri ( * 1872 ) Camargo ( 1872 ) Le Papillon ( *
1874 ) Ondine ( as `` The Naiad and the Fisherman '' ) ( * 1874 , * 1892 ) The Bandits ( 1875 ) The Adventures of Peleus ( 1876 , * 1897 ) A Midsummer Night 's
Dream ( 1876 ) La Bayadère ( 1877 , * 1900 ) Roxana ( 1878 ) Ariadne ( 1878 ) The Daughter of the Snows ( 1879 ) Frizak the Barber ( 1879 ) Mlada ( 1879 ,
</item 20>
=== END ITEM id=aa9d2871e2377748 ===
