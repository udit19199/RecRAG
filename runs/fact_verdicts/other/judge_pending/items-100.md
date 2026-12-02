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

=== ITEM id=9f1f9cba77163425 ===
Gold sentences and facts:
Sentence 0: Todos Me Miran (""Everyone looks at me"") is a single from the Mexican artist Gloria Trevi reaching number 32 on Latin charts, and becoming a club anthem that confirmed Trevi's status as a gay icon.
  Fact 0.0: Todos Me Miran ('Everyone looks at me') is a single from the Mexican artist Gloria Trevi.
  Fact 0.1: Todos Me Miran reached number 32 on Latin charts.
  Fact 0.2: Todos Me Miran became a club anthem.
  Fact 0.3: Todos Me Miran confirmed Trevi's status as a gay icon.
Sentence 1: Gloria Trevi (] ; born Gloria de los Ángeles Treviño Ruiz on February 15, 1968) is a Mexican singer and songwriter.
  Fact 1.0: Gloria Trevi was born Gloria de los Angeles Trevino Ruiz.
  Fact 1.1: Gloria Trevi was born on February 15, 1968.
  Fact 1.2: Gloria Trevi is a Mexican singer.
  Fact 1.3: Gloria Trevi is a Mexican songwriter.

Retrieved items:
<item 1>
A Cambio de Que
"A Cambio de Que" (In Exchange for What) is a song written by Xavier Santos Córtes and first performed by Mexican singer Marisela from her studio album
"Completamente Tuya".

 The song has been covered by several artists which have ranked on the music charts.

 Latin pop band Corvo covered the song in 1999 which reached #18 on the Hot Latin Songs chart in the United States.

 Mexican band Palomo's cover peaked at #31 on the Regional Mexican Airplay chart.

 American singer Huey Dunbar recorded "A Cambio de Que" on his debut studio album "Yo Si Me Enamore" (2001).

 This version peaked at #16 on the Tropical Songs chart.

 Mexican duranguense band Alacranes Musical covered the song on the album of the same name in 2004 which reached #25 on the Regional Mexican Airplay chart.
</item 1>

<item 2>
Todos Me Miran
Todos Me Miran (""Everyone looks at me"") is a single from the Mexican artist Gloria Trevi reaching number 32 on Latin charts, and becoming a club anthem that
confirmed Trevi's status as a gay icon.

 The song, as interpreted in the music video, is about a young man who dares to crossdress in spite of society's opinions.
</item 2>

<item 3>
De Contrabando
"De Contrabando" ("Smuggled") is a song written by Joan Sebastian.

 It was first performed by Mexican singer Imelda, and included on her album "Aparentemente", released in 1991.

 Six years later, was performed by fellow Mexican singer Zayda Y Los Culpables and released by Musart Records as the second single from her self-titled album in
1997.

 Mexican-American singer Jenni Rivera recorded a cover version for her studio album "Parrandera, Rebelde y Atrevida".

 "De Contrabando" was released as the second single from the album in 2006.

 In the United States, the song peaked at number fourteen on the "Billboard" Hot Latin Songs chart and number one on the "Billboard" Regional Mexican Songs
chart.

 The song was nominated for a Lo Nuestro Award for Regional Mexican Song of the Year at the 2007 Lo Nuestro Awards.

 Rivera was also recognized for Regional Mexican Female Artist of the Year.

 Rivera was also awarded Regional Mexican Airplay Song of the Year for at the 2007 Latin "Billboard" Music Awards.
</item 3>

<item 4>
Dirty Dancer
"Dirty Dancer" is a song by Spanish recording artist Enrique Iglesias and American recording artist Usher, recorded for Iglesias' sixth studio album,
"Euphoria", and included on Usher's EP "Versus".

 A remix of the song, which features American rapper Lil Wayne and American singer Nayer, was released on 9 May 2011 by Universal Music Group as the sixth
single from "Euphoria".

 Written by the two singers with Evan Bogart, Erika Nuri and David Quiñones and producer RedOne, "Dirty Dancer" is a dance-pop song with rave music influences.
</item 4>

<item 5>
Emilio Fernández
Emilio "El Indio" Fernández (born Emilio Fernández Romo, ] ; March 26, 1904 – August 6, 1986) was a Mexican film director, actor and screenwriter.

 He was one of the most prolific film directors of the Golden Age of Mexican cinema in the 1940s and 1950s.

 He is best known for his work as director of the film "Maria Candelaria" (1944), which won the Palme d'Or award at the 1946 Cannes Film Festival.

 As an actor, he worked in numerous film productions in Mexico and in Hollywood.
</item 5>

<item 6>
Rasel
Rafael Abad Anselmo (born in Seville, Spain on December 23, 1981) better known by his stage name Rasel, is a Spanish singer, with various influences including
rap, reggae, R&B and dance music.

 His debut was with "Publicidad engañosa" in 2007.

 His biggest commercial success is the 2012 hit "Me pones tierno" featuring Carlos Baute reaching #6 on the Spanish Singles Chart.

 He is signed to Warner Music.
</item 6>

<item 7>
La Trayectoria (Gloria Trevi album)
La Trayectoria (In English: The Trajectory) is a 2006 double live CD and multimedia DVD release by the Mexican singer Gloria Trevi.

 The DVD includes scenes from parts of the tour from the Palacio de los Deportes of the Mexico City and The Arena Monterrey and the CD includes four new songs
like: "Todos Me Miran" (They All Look At Me) is the first single compilation study of Mexican singer "Gloria Trevi", this is an unreleased song from the album.
</item 7>

<item 8>
Maria Katzarava
Maria Katzarava (born 1984) is an opera singer from Mexico who achieved international fame by winning first place in the Operalia competition in the opera and
zarzuela categories.

 Prior to this, she came to the attention of notable Mexican tenor Ramón Vargas, who helped her get a scholarship, and then won Mexico's Carlo Morelli national
singing competition in 2005, which earned her a debut at the Palacio de Bellas Artes.

 Since winning the Operalia competition, Katzarava has performed in Europe, where she currently lives, Asia and the Americas.

 She currently trains with soprano Mirella Freni.
</item 8>

<item 9>
Mexico Espanol Airplay
Mexico Espanol Airplay is a record chart published weekly by "Billboard" magazine for Spanish language singles released in Mexico.

 According to "Billboard"' s electronic database, the first chart was published on October 1, 2011, with the track "Amor Clandestino" by Mexican band Maná at
number one; in the same year, fellow Mexican duo Jesse & Joy reached the top of the chart with their single "¡Corre!

", the first of their six number-one singles in the chart, the most for any act. "

¡Corre!"

 also won the Latin Grammy Awards for Record of the Year and Song of the Year in 2012.

 Starting on December 1, 2012, Mexican singer Thalía spent 10 non-consecutive weeks at number-one with "Manías", the first single from the album "Habítame
Siempre", which won the Lo Nuestro Award for Pop Album of the Year. "

Hoy Tengo Ganas de Ti" by Mexican artist Alejandro Fernández and American singer Christina Aguilera reached number-one in 2013, and also peaked at number four
in Spain.
</item 9>

<item 10>
Fernando Fernández (actor)
Fernando Fernández "El Crooner de México" (1916–1999) was a Mexican actor and singer.

 He was born on November 9, 1916, in Monterrey, Mexico, and died in Mexico City, Mexico, on November 24, 1999.

 Fernando was the son of Eloisa Reyes.

 He was brother of the famous film director Emilio Fernández and actor Jaime Fernández.

 He was married to singer Lupita Palomera, who died in 2008.

 Fernando Fernández was known as "the Crooner of Mexico."
</item 10>

<item 11>
Tu Ángel de la Guarda
Tu Ángel de la Guarda ("Your guardian angel") is Gloria Trevi's second album, and it contained one of her signature songs and her most widely known hit, "Pelo
Suelto".

 It also contained other hit songs such as "Tu angel de la guarda", "Ya no", "Virgen de las virgenes", and "Hoy me ire de casa".

 This album was very controversial different from other artists' albums such as Lucero.

 "Virgen de las virgenes" mocked girls who said they were virgins but had actually lost their virginity, and "¡Ya no!"

 went against the machismo movement of México.

 Following the release of the album, Gloria was working hard in promoting radio, television and print media.

 Trevi first traveled abroad visiting American Union countries, Puerto Rico, Argentina, Colombia, Guatemala, Venezuela, Costa Rica, and received a Gold and
Platinum for high sales achieved.
</item 11>

<item 12>
Premio Lo Nuestro 2003
In the Regional Mexican, Pilar Montenegro took three awards for Regional Mexican Song of the Year, Pop Song of the Year ("Quitame Ese Hombre"), and for Best
Regional Mexican Female Artist.

 In the tropical genre, Celia Cruz took home with four great awards of the night for Best Salsa Performance, Best Tropical Female Artist, Best Tropical Song of
the year and Tropical Album of the Year.

 At the night, the greatest performance was a medley of top Latin hits from the last 15 years, performed by the artists that made them famous, including Vikki
Carr, Son by Four, Los Ilegales, La Mafia, Luis Enrique, Wilfrido Vargas and Olga Tañón.

 There was a great tribute to Celia Cruz by the world-famous salsa group "Fania All-Stars", of which Cruz was a member during the 1970s, reunited for an
exclusive performance that rocked the house.
</item 12>

<item 13>
Carlos Santana
Carlos Santana    (born July 20, 1947) is a Mexican and American musician who first became famous in the late 1960s and early 1970s with his band, Santana,
which pioneered a fusion of rock and Latin American music.

 The band's sound featured his melodic, blues-based guitar lines set against Latin and African rhythms featuring percussion instruments such as timbales and
congas not generally heard in rock music.

 Santana continued to work in these forms over the following decades.

 He experienced a resurgence of popularity and critical acclaim in the late 1990s.

 In 2003 "Rolling Stone" magazine listed Santana at number 20 on their list of the 100 Greatest Guitarists of All Time.

 He has won 10 Grammy Awards and three Latin Grammy Awards.
</item 13>

<item 14>
Rosa Venus
Rosa Venus is a Rock en español album recorded by Mexican rock band Fobia.

 The album was released on July 26, 2003.

 Songs include "Hoy tengo miedo", previously recorded their previous album "Wow 87*04", "No eres yo", and "200 Sabados".

 This is Fobia's first full-length album since Amor Chiquito of 1995.
</item 14>

<item 15>
Todos Los Romances
Todos Los Romances (English: "All the Romances" ) is a three-disc compilation album by Mexican singer Luis Miguel.

 Released on 11 August 1998 by WEA Latina, the record features the three previously released "Romance"-themed albums in which Miguel covered classic boleros in
each of them: "Romance" (1991), "Segundo Romance" (1994), and "Romances" (1997).

 An editor for AllMusic rated the album four of five stars.

 Commercially, "Todos Los Romances" peaked at number four in Spain and was certified double Platinum in the country.

 It also achieved Gold status in Argentina and peaked at number 12 on the "Billboard"'s Top Latin Albums in the United States.
</item 15>

<item 16>
Comedy in the Golden Age of Mexican cinema
Sadly, it was not as successful as many directors and film maker though it would be.

 Many failed to correctly synchronize the audio with the picture.

 Although to some extent it may have been unsuccessful, it is agreeable that it helped revolutionize film in Latin America.

 Mexico’s film industry takes its height post “El Cine Sonoro” to what is known as “The Golden Age”.

 Many film members consider this one of the most successful eras in the history of Mexican cinema.

 Many recognize the films of this era when they see black and white.

 It is also important to note that the films also portrayed social issues.

 Some of the most influential directors and actors are Emilio Fernández, Raul De Anda, Roberto B. Cervenna, Cantinflas, Vitola, Tin Tan, etc.

 The focus of this article will be on some of top grossing comedian actors of the time Cantinflas, Tin Tan, Clavillazo and others.
</item 16>

<item 17>
Gloria Trevi
Gloria Trevi (] ; born Gloria de los Ángeles Treviño Ruiz on February 15, 1968) is a Mexican singer and songwriter.
</item 17>

<item 18>
No eres tú, soy yo
No eres tú, soy yo (English: It's not you, it's me ) is a 2010 Mexican romantic comedy directed by Alejandro Springall starring Eugenio Derbez, Alejandra Barros
and Martina García and based on the Argentinean film "No sos vos, soy yo" (2004), written by Juan Taratuto.

 It was produced by Matthias Eherenberg and filmed in Mexico City.
</item 18>

<item 19>
Looking Through Your Eyes
"Looking Through Your Eyes" is the lead single for the by American country pop recording artist LeAnn Rimes.

 The song placed at number four on the Adult Contemporary charts, number 18 on the "Billboard" Hot 100 chart, and number 38 in the UK.

 The song was also featured on Rimes' album "Sittin' on Top of the World".

 The song was performed on screen as a duet by The Corrs with Bryan White.

 Andrea Corr provided the singing voice for the female lead of Kayley and Bryan White provided the singing voice for the male lead of Garrett.

 It was also performed by David Foster as an instrumental on the soundtrack.
</item 19>

<item 20>
Premio Lo Nuestro 2003
Premio Lo Nuestro 2003 was the 15th anniversary of the awards.

 the show was hosted by Mexican presenters Marco Antonio Regil and Adal Ramones.

 Juanes, Thalía, Marc Anthony, Pilar Montenegro, Sin Bandera, Banda el Recodo and other Latin music greats gave electrifying performances.

 In the show, there was 36 awards winners with 135 nominations.

 In Pop genre, Awards was given for : Album of the Year, Best Male Artist, Best Female Artist, Best Group or duo, Best New Artist and Song of the Year.

 In Rock Genre : Best Rock Album and Best rock Performer of the Year.

 In Tropical genre : Best Tropical Album of the Year, Best Tropical Male Artist, Best Tropical Female Artist, Best Tropical Group or Duo of the Year, Best
Tropical New Artist, Tropical Song of the Year, Best Merengue Performance, Best Salsa Performance and Best Traditional Performance.

 Juanes was the biggest winner of night, took home four awards Best Pop Male Artist, Best Music Video, Best Rock Performance, and Pop Song of the Year .
</item 20>
=== END ITEM id=9f1f9cba77163425 ===

=== ITEM id=b8d024ff377a7516 ===
Gold sentences and facts:
Sentence 0: Alan Young (born Angus Young; November 19, 1919 – May 19, 2016) was a British-born Canadian-American actor, voice actor, comedian and radio and television host/personality who "TV Guide" called "The Charlie Chaplin of Television".
  Fact 0.0: Alan Young was born Angus Young.
  Fact 0.1: Alan Young was born on November 19, 1919.
  Fact 0.2: Alan Young died on May 19, 2016.
  Fact 0.3: Alan Young was a British-born Canadian-American actor.
  Fact 0.4: Alan Young was a voice actor.
  Fact 0.5: Alan Young was a comedian.
  Fact 0.6: Alan Young was a radio and television host/personality.
  Fact 0.7: TV Guide called Alan Young "The Charlie Chaplin of Television".
Sentence 1:  Young was also the voice of Disney's Scrooge McDuck for over thirty years, first in the Academy Award-nominated short film "Mickey's Christmas Carol" (1983) and in various other films, TV series and video games until his death.
  Fact 1.0: Alan Young was the voice of Disney's Scrooge McDuck for over thirty years.
  Fact 1.1: Alan Young first voiced Scrooge McDuck in the Academy Award-nominated short film "Mickey's Christmas Carol" (1983).
  Fact 1.2: Alan Young voiced Scrooge McDuck in various other films, TV series and video games.
  Fact 1.3: Alan Young voiced Scrooge McDuck until his death.
Sentence 2:  During the 1940s and 1950s, he starred in his own variety/comedy sketch shows "The Alan Young Show" on radio and television, the latter gaining him two Emmy Awards in 1951.
  Fact 2.0: During the 1940s and 1950s, Alan Young starred in his own variety/comedy sketch shows "The Alan Young Show" on radio and television.
  Fact 2.1: The television version of "The Alan Young Show" gained Alan Young two Emmy Awards in 1951.
Sentence 3:  The cartoon is an adaptation of Charles Dickens' "A Christmas Carol", starring Scrooge McDuck as Ebenezer Scrooge.
  Fact 3.0: The cartoon is an adaptation of Charles Dickens' "A Christmas Carol".
  Fact 3.1: The cartoon stars Scrooge McDuck as Ebenezer Scrooge.

Retrieved items:
<item 1>
Frankie Darro
Frankie Darro (born Frank Johnson, Jr.

 December 22, 1917 – December 25, 1976) was an American actor and later in his career a stuntman.

 He began his career as a child actor in silent films, progressed to lead roles and co-starring roles in adventure, western, dramatic, and comedy films, and
later became a character actor and voice-over artist.

 He is known for his role as Lampwick, the unlucky boy turned into a donkey in Walt Disney's 2nd animated feature, "Pinocchio", which was originally released in
February 1940.
</item 1>

<item 2>
The Rescuers
The Rescuers is a 1977 American animated comedy-drama adventure film produced by Walt Disney Productions and first released on June 22, 1977, by Buena Vista
Distribution.

 The 23rd Disney animated feature film, the film is about the Rescue Aid Society, an international mouse organization headquartered in New York City and
shadowing the United Nations, dedicated to helping abduction victims around the world at large.

 Two of these mice, jittery janitor Bernard (Bob Newhart) and his co-agent, the elegant Miss Bianca (Eva Gabor), set out to rescue Penny (Michelle Stacy), an
orphan girl being held prisoner in the Devil's Bayou by treasure huntress Madame Medusa (Geraldine Page).
</item 2>

<item 3>
Scrooge (1951 film)
Scrooge is a 1951 British fantasy drama film and an adaptation of Charles Dickens' "A Christmas Carol" (1843).

 It stars Alastair Sim as Ebenezer Scrooge, and was produced and directed by Brian Desmond Hurst, with a screenplay by Noel Langley.

 It was released as A Christmas Carol in the United States.
</item 3>

<item 4>
Townsend Coleman
Townsend Putnam Coleman III (born May 28, 1954) is an American voice actor who performed in many animated series and TV commercials beginning in the early
1980s.

 Among his most notable roles are Michaelangelo from "Teenage Mutant Ninja Turtles", Wayne Gretzky on "ProStars" and the title character in "Where's Waldo?

" and the eponymous "The Tick" and he also did additional voices in "Dexter's Laboratory", "The Powerpuff Girls", "Adventure Time", "Animaniacs", "The Buzz on
Maggie", "Camp Lazlo", "CatDog", "Catscratch", "Danny Phantom", "Dave the Barbarian", "", "The Fairly OddParents", "Foster's Home for Imaginary Friends",
"Gravity Falls", "Hi Hi Puffy AmiYumi", "", "The Loud House", "The Mighty B!

", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia
2000" (1999) and "Sing" (2016)
</item 4>

<item 5>
A Christmas Carol (2009 film)
A Christmas Carol is a 2009 American 3D computer animated motion-capture fantasy film written and directed by Robert Zemeckis.

 It is an adaptation of the Charles Dickens story of the same name and stars Jim Carrey in a multitude of roles, including Ebenezer Scrooge as a young,
middle-aged, and old man, and the three ghosts who haunt Scrooge.

 The film also features supporting roles done by Gary Oldman, Colin Firth, Bob Hoskins, Robin Wright, and Cary Elwes.
</item 5>

<item 6>
Wreck-It Ralph
Wreck-It Ralph is a 2012 American 3D computer-animated fantasy-comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 52nd Disney animated feature film.

 The film was directed by Rich Moore, who has directed episodes of "The Simpsons" and "Futurama", and the screenplay was written by Phil Johnston and Jennifer
Lee from a story by Moore, Johnston, and Jim Reardon.

 John Lasseter served as the executive producer.

 The film features the voices of John C. Reilly, Sarah Silverman, Jack McBrayer, and Jane Lynch.

 The film tells the story of the eponymous arcade game villain who rebels against his role and dreams of becoming a hero.

 He travels between games in the arcade and ultimately must eliminate a dire threat that could affect the entire arcade and one that Ralph himself
unintentionally started.
</item 6>

<item 7>
Sherry Alberoni
Sharyn Eileen "Sherry" Alberoni (born December 4, 1946) is an American actress and voice artist.

 Alberoni got her start as a Mouseketeer on the weekday ABC television program "The Mickey Mouse Club".

 As an adult, she became a voice artist for Hanna-Barbera Productions.

 Besides providing voices for numerous incidental characters in series such as "Jeannie", Alberoni is best known as the voice of nasty rich-girl Alexandra Cabot
from "Josie and the Pussycats" , "superhero-in-training" Wendy from the first season of "Super Friends", the heroic robot, Bo in "Mighty Orbots" and
Glumdalclitch in "The Three Worlds of Gulliver".

 In 1971, she starred alongside Patty Andrews in the Sherman Brothers stage musical, "Victory Canteen".
</item 7>

<item 8>
Alan Young
Alan Young (born Angus Young; November 19, 1919 – May 19, 2016) was a British-born Canadian-American actor, voice actor, comedian and radio and television
host/personality who "TV Guide" called "The Charlie Chaplin of Television".

 He was best known for his role as naive Wilbur Post in the television comedy series "Mister Ed" (1961–1966).

 Young was also the voice of Disney's Scrooge McDuck for over thirty years, first in the Academy Award-nominated short film "Mickey's Christmas Carol" (1983)
and in various other films, TV series and video games until his death.

 During the 1940s and 1950s, he starred in his own variety/comedy sketch shows "The Alan Young Show" on radio and television, the latter gaining him two Emmy
Awards in 1951.

 He also appeared in a number of feature films, starting from 1946, including the 1960 film "The Time Machine" and from the 1980s gaining a new generation of
viewers appearing in numerous Walt Disney Productions films as both an actor and voice actor.
</item 8>

<item 9>
Toy Story 3
The film features an ensemble voice cast with Tom Hanks, Tim Allen, Joan Cusack, Don Rickles, Wallace Shawn, John Ratzenberger, Estelle Harris, Jodi Benson, and
John Morris reprising their roles from the previous films, along with Blake Clark as the voice of Slinky Dog (because Jim Varney died ten years before the
release of the film) and Ned Beatty, Michael Keaton, Whoopi Goldberg, Timothy Dalton, Kristen Schaal, Bonnie Hunt, and Jeff Garlin voicing the new characters
introduced in this film.
</item 9>

<item 10>
Scrooge (1935 film)
Scrooge is a 1935 British fantasy film directed by Henry Edwards and starring Seymour Hicks, Donald Calthrop and Robert Cochran.

 Hicks appears as Ebenezer Scrooge, the miser who hates Christmas.

 It was the first sound version of the Charles Dickens classic "A Christmas Carol", not counting a 1928 short subject that now appears to be lost.

 Hicks had previously played the role of Scrooge on the stage many times beginning in 1901, and again in a 1913 British silent film version.
</item 10>

<item 11>
Mr. Fezziwig
Mr. Fezziwig is a character from the novel "A Christmas Carol" created by Charles Dickens to provide contrast with Ebenezer Scrooge's attitudes towards business
ethics.

 Scrooge, who apprenticed under Fezziwig, is the very antithesis of the person he worked for as a young man.

 Mr. Fezziwig is portrayed as a jovial, foppish man with a large Welsh wig.

 In Act I, Scene 5 of "A Christmas Carol", the Ghost of Christmas Past takes Scrooge to revisit his youthful days in Fezziwig's world located at the cusp of the
Industrial Revolution.

 Dickens used Fezziwig to represent a set of communal values and a way of life which was quickly being swept away in the economic turmoil of the early
nineteenth century.
</item 11>

<item 12>
A Christmas Carol
A Christmas Carol in Prose, Being a Ghost-Story of Christmas, commonly known as A Christmas Carol, is a novella by Charles Dickens, first published in London by
Chapman & Hall in 1843; the first edition was illustrated by John Leech.

 "A Christmas Carol" tells the story of Ebenezer Scrooge, an old miser who is visited by the ghost of his former business partner Jacob Marley and the Ghosts of
Christmas Past, Present and Yet to Come.

 After their visits Scrooge is transformed into a kinder, gentler man.
</item 12>

<item 13>
Ebenezer (film)
Ebenezer is a 1998 Canadian made-for-television re-telling of Charles Dickens' classic "A Christmas Carol" with Jack Palance giving a performance as Ebenezer
Scrooge, á la Western genre.

 After a half-century of screen presence, in one of Palance's final projects before his retirement.
</item 13>

<item 14>
Scar (Disney)
Scar is a fictional character who appears in Walt Disney Pictures' 32nd animated feature film "The Lion King" (1994).

 The character is voiced by English actor Jeremy Irons, while his singing voice is provided by both Irons and American actor Jim Cummings, the latter of whom
was hired to replace Irons when the former damaged his singing voice.

 Subsequently, Scar makes minor appearances in the film's sequel " "(1998) and "The Lion King 1½ "(2004), in both of which he is voiced entirely by Cummings, as
well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by American actor John Vickery.
</item 14>

<item 15>
Scrooge, or, Marley's Ghost
Scrooge, or, Marley's Ghost is a 1901 British short silent drama film, directed by Walter R. Booth, featuring the miserly Ebenezer Scrooge confronted by
Marley's ghost and given visions of Christmas past, present, and future, is the earliest known film adaptation of Charles Dickens's 1843 novel "A Christmas
Carol".

 The film, "although somewhat flat and stage-bound to modern eyes," according to Ewan Davidson of BFI Screenonline, "was an ambitious undertaking at the time,"
as, "not only did it attempt to tell an 80 page story in five minutes, but it featured impressive trick effects, superimposing Marley's face over the door
knocker and the scenes from his youth over a black curtain in Scrooge's bedroom."
</item 15>

<item 16>
Mickey's Christmas Carol
Mickey's Christmas Carol is a 1983 American animated featurette produced by Walt Disney Productions and released by Buena Vista Distribution.

 It was directed and produced by Burny Mattinson.

 The cartoon is an adaptation of Charles Dickens' "A Christmas Carol", starring Scrooge McDuck as Ebenezer Scrooge.

 Many other Disney characters, primarily from the Mickey Mouse universe, "Robin Hood", and "The Adventures of Ichabod and Mr. Toad", were cast throughout the
film.
</item 16>

<item 17>
Scrooge (1913 film)
Scrooge is a 1913 British black and white silent film based on the 1843 novel "A Christmas Carol" by Charles Dickens.

 It starred Seymour Hicks as Ebenezer Scrooge.

 In the United States it was released in 1926 as "Old Scrooge".
</item 17>

<item 18>
Winnie the Pooh (2011 film)
The film is directed by Stephen Anderson and Don Hall, adapted from Milne's books by a story team led by Burny Mattinson, produced by Peter Del Vecho, Clark
Spencer, John Lasseter, and Craig Sost, and narrated by John Cleese.
</item 18>

<item 19>
Donald Duck
Donald Duck is a cartoon character created in 1934 at Walt Disney Productions.

 Donald is an anthropomorphic white duck with a yellow-orange bill, legs, and feet.

 He typically wears a sailor shirt and cap with a bow tie.

 Donald is most famous for his semi-intelligible speech and his mischievous and temperamental personality.

 Along with his friend Mickey Mouse, Donald is one of the most popular Disney characters and was included in TV Guide's list of the 50 greatest cartoon
characters of all time in 2002.

 He has appeared in more films than any other Disney character, and is the most published comic book character in the world outside of the superhero genre.
</item 19>

<item 20>
Pinocchio (1957 TV-musical)
Pinocchio, a 1957 television production of "Pinocchio", is a live (and live-action) musical version starring Mickey Rooney in the title role of the puppet who
wishes to become a real boy.

 Based on the novel by Carlo Collodi which also inspired the classic Walt Disney animated film, this version featured a now-forgotten new score by Alec Wilder
and William Engvick.

 It was telecast once on NBC as a television special, and, as far as is known, never rebroadcast by NBC, or even restaged with a different cast as was Rodgers
and Hammerstein's "Cinderella".

 Nor has it ever been issued on VHS or DVD.

 Other notable actors who appeared in the special included Walter Slezak (as Geppetto), Fran Allison (as the Blue Fairy), Martyn Green (as the Fox), Jerry
Colonna (as a Ringmaster), and Stubby Kaye as a Town Crier, a role he repeated in Wilder and Engvick's 1958 television musical, "Hansel and Gretel".

 "Pinocchio" was directed by noted Broadway choreographer Hanya Holm.
</item 20>
=== END ITEM id=b8d024ff377a7516 ===

=== ITEM id=f694c7d85fc4919e ===
Gold sentences and facts:
Sentence 0: In 2012 , Maryse was featured on the cover of Le Journal de Montréal , and on MDA Show of Strength with The Miz and other celebrities . In 2015 , Ouellet had roles in Sharknado 3 : Oh Hell No ! and in Santa 's Little Helper , the latter starring Ouellet 's husband , The Miz . In the same year , she appeared on the E ! reality television series WAGS . In 2016 , it was announced that Maryse would appear as a main cast member on the sixth season of Total Divas , which prompted her return to WWE . In June 2017 , Maryse along with Miz were cover of the DUB Magazine with a Jeep car . In 2018 , Maryse along with The Miz will star in a reality television series titled Miz & Mrs .
  Fact 0.0: In 2012, Maryse was featured on the cover of Le Journal de Montréal.
  Fact 0.1: In 2012, Maryse was featured on MDA Show of Strength with The Miz.
  Fact 0.2: In 2012, Maryse was featured on MDA Show of Strength with other celebrities.
  Fact 0.3: In 2015, Ouellet had a role in Sharknado 3: Oh Hell No!
  Fact 0.4: In 2015, Ouellet had a role in Santa's Little Helper.
  Fact 0.5: Santa's Little Helper starred Ouellet's husband, The Miz.
  Fact 0.6: In 2015, Ouellet appeared on the E! reality television series WAGS.
  Fact 0.7: In 2016, it was announced that Maryse would appear as a main cast member on the sixth season of Total Divas.
  Fact 0.8: The 2016 announcement prompted Maryse's return to WWE.
  Fact 0.9: In June 2017, Maryse and Miz were on the cover of DUB Magazine with a Jeep car.
  Fact 0.10: In 2018, Maryse and The Miz will star in a reality television series titled Miz & Mrs.
Sentence 1: In late - 2011 , she announced plans for a clothing and jewelry line called House of Maryse , and later began working as a realtor . In November 2016 , she began starring in the reality television series Total Divas on E ! as part of the main cast . She and her husband The Miz will also star in their own reality show titled Miz & Mrs. that will premiere in 2018 .
  Fact 1.0: In late 2011, Maryse announced plans for a clothing and jewelry line called House of Maryse.
  Fact 1.1: Maryse later began working as a realtor.
  Fact 1.2: In November 2016, Maryse began starring in the reality television series Total Divas on E! as part of the main cast.
  Fact 1.3: Maryse and her husband The Miz will also star in their own reality show titled Miz & Mrs.
  Fact 1.4: The reality show Miz & Mrs. will premiere in 2018.

Retrieved items:
<item 1>
Maryse Ouellet
She is currently inactive due to her maternity leave . After spending years modeling , including winning Miss Hawaiian Tropic Canada in 2003 , Ouellet was hired
by the professional wrestling promotion WWE in August 2006 , after she participated in the WWE Diva Search competition . She spent time in Ohio Valley Wrestling
and Florida Championship Wrestling , WWE 's developmental territories , before being assigned to the SmackDown brand in 2008 . In December 2008 , Maryse won her
first WWE Divas Championship and held it for seven months , which is the third longest reign in the championship 's history . In April 2009 , she was drafted to
the Raw brand , and won the WWE Divas Championship for the second time in February 2010 , making her the first wrestler to have held the championship on more
than one occasion . In mid-2010 , she became the co-host of NXT and the manager of Ted DiBiase , prior to her release from the company in October 2011 . In
April 2016 , she returned to the company and became the manager of her husband The Miz , managing him to three Intercontinental Championship reigns .
</item 1>

<item 2>
Maryse Ouellet
On the June 21 episode of Raw , after Ted DiBiase fired Virgil , Maryse became DiBiase 's new personal assistant . At Money in the Bank , on July 18 , Maryse
accompanied DiBiase in his Money in the Bank ladder match for the WWE Championship contract , which she tried to pick the briefcase , but was stopped by John
Morrison . Along with DiBiase , Maryse was announced as a mentor for Brodus Clay for the fourth season of NXT on November 30 . On Raw , on December 13 , Maryse
was involved in a battle royal to determine the winner of the Diva of the Year Slammy Award , but was eliminated by Natalya . Clay traded his mentors , Maryse
and DiBiase , for Alberto Del Rio on the January 25 , 2011 episode of NXT . In late September 2010 , Maryse was involved in an storyline with Goldust , in which
he stole the Million Dollar Championship from DiBiase , and lost a subsequent mixed tag team match against Goldust and Aksana on October 26 .
</item 2>

<item 3>
Maryse Ouellet
On the January 23 , 2009 episode of SmackDown , Maryse returned and sat at ringside commentating during a Divas ' tag team match . She returned to in - ring
action on February 20 , teaming with Michelle McCool in a win against Maria and Eve Torres , where she pinned Torres . Maryse wrestling during the WrestleMania
XXV event in April 2009 Maryse made her first appearance on Raw on March 2 , as a commentator for a match involving the WWE Women 's Champion Melina , with
Maryse attacking her after the match . The following week , Maryse made her in - ring debut on Raw in a champion vs champion lumberjill match , which she
defeated Melina . The rivalry extended to a tag team match on SmackDown on March 13 , where Melina and Maria defeated McCool and Maryse . On March 27 episode of
SmackDown , Maryse made her first championship defense , losing by disqualification after the returning Gail Kim attacked Maryse and McCool , and thus retained
the championship .
</item 3>

<item 4>
Maryse Ouellet
On March 8 , Maryse became the co-host of NXT , alongside Matt Striker . As part of NXT Redemption , Maryse was involved in several romantic storylines , most
notably with Yoshi Tatsu , Lucky Cannon , and Hornswoggle . In April , DiBiase made an ultimatum to Maryse for her to choose to continue on the NXT or continue
with him . The following week , Maryse chose to continue appearing on NXT , disbanding their alliance in the process . In August , Maryse underwent surgery for
an abdominal hernia and took time off WWE programming . After two months of inactivity , Maryse was released from her WWE contract on October 28 . Independent
circuit ( 2012 ) ( edit ) On October 5 , 2012 , Maryse appeared at the Family Wrestling Entertainment ( FWE ) event Back 2 Brooklyn , performing live commentary
. She began appearing regularly for FWE , where she commentated during women 's matches .
</item 4>

<item 5>
Maryse Ouellet
Ouellet then started competing in singles and tag team competition , before managing Ted DiBiase , Jr. in December 2007 , and was at ringside when he captured
the FCW Southern Heavyweight Championship . She continued making sporadic appearances in FCW until January 2008 . Early feuds ( 2006 -- 2008 ) ( edit ) On the
September 22 , 2006 episode of SmackDown ! , Ouellet , known as simply Maryse , was shown on the TitanTron welcoming the Montreal viewers in French to the
season premiere of SmackDown ! on the CW Network . Maryse made her first official televised appearance on the May 21 , 2007 episode of Raw to present American
rapper Timbaland 's new music video for the single `` Throw It on Me '' , in which she had appeared . Maryse in 2008 By the time she began appearing regularly
on SmackDown at the beginning of 2008 , she had adopted a snobby attitude and become a villainous character .
</item 5>

<item 6>
Maryse Ouellet
. TMZ . February 22 , 2014 . Retrieved March 21 , 2014 . Jump up ^ `` The Miz and Maryse are expecting their first child '' . Retrieved March 19 , 2018 . Jump
up ^ Waldman , Jon ( April 25 , 2009 ) . `` Smackdown : UK gets a strong episode of SD ! '' . Slam ! Sports . Canadian Online Explorer . Retrieved February 14 ,
2010 . Jump up ^ David , Stephens ( January 4 , 2010 ) . `` WWE Raw Results -- 1 / 4 / 10 '' . WrestleView . Retrieved April 9 , 2016 . Jump up ^ David ,
Stephens ( May 17 , 2010 ) . `` WWE Raw Results -- 5 / 17 / 10 '' . WrestleView . Retrieved April 9 , 2016 . Jump up ^ Tedesco , Mike ( December 26 , 2008 ) .
</item 6>

<item 7>
Maryse Ouellet
She began appearing regularly for FWE , where she commentated during women 's matches . Return to WWE ( edit ) Managing the Miz ( 2016 -- present ) ( edit )
Maryse celebrating along The Miz after winning the Intercontinental Championship at a Raw event in April 2016 On April 4 , 2016 episode of Raw , the episode
after WrestleMania 32 , Maryse returned during a WWE Intercontinental Championship match between the champion Zack Ryder and her husband , The Miz . During the
match , Maryse slapped Ryder 's father , who was in the front row , in order to distract Ryder and allowed Miz to capture the championship for the fifth time ,
thus becoming his manager in the process , where the two then became an on - screen power couple . She formally re-introduced herself three days later on the
April 7 episode of SmackDown before once more helping Miz to retain his championship over Ryder . She then began to cut various promos with Miz as his host
during the `` Miz TV '' segments , while calling themselves the `` It '' Couple .
</item 7>

<item 8>
Maryse debuted in WWE in 2008, feuding with Michelle McCool before winning her first Divas Championship that December. Her 216-day reign was then the title’s
longest; she won it again in 2010, becoming its first two-time champion, but lost it to Eve Torres. After knee surgery, she managed Ted DiBiase, co-hosted NXT,
and left WWE in 2011. Returning in 2016, she helped husband The Miz retain and win the
</item 8>

<item 9>
Maryse Ouellet
In late - 2011 , she announced plans for a clothing and jewelry line called House of Maryse , and later began working as a realtor . In November 2016 , she
began starring in the reality television series Total Divas on E ! as part of the main cast . She and her husband The Miz will also star in their own reality
show titled Miz & Mrs. that will premiere in 2018 . Contents ( hide ) 1 Early life and career 2 Professional wrestling career 2.1 World Wrestling Entertainment
/ WWE 2.1. 1 Diva Search and developmental territories ( 2006 -- 2007 ) 2.1. 2 Early feuds ( 2006 -- 2008 ) 2.1. 3 Divas Champion ( 2008 -- 2010 ) 2.1. 4
Managing Ted DiBiase and departure ( 2010 -- 2011 ) 2.2 Independent circuit ( 2012 ) 2.3 Return to WWE 2.3.
</item 9>

<item 10>
Maryse Ouellet
On April 5 , Maryse competed in a 25 - Diva Miss WrestleMania battle royal at WrestleMania XXV , but she was eliminated by Beth Phoenix and the match was won by
Santina Marella ( Santino Marella dressed in drag ) . Maryse made her last appearance on SmackDown on April 24 , retaining her championship against Gail Kim .
As part of the 2009 WWE Draft on April 13 , Maryse was drafted to the Raw brand , and in the process , the Divas Championship became exclusive to Raw . She made
her first appearance as part of the brand on April 27 , teaming with Beth Phoenix , Rosa Mendes , and Jillian Hall in a loss to Santina Marella , Mickie James ,
Brie Bella and Kelly Kelly . Maryse then began feuding with Mickie James after she cost James a number one contender 's battle royal , which was eventually won
by Kelly Kelly , by spraying hairspray in her eyes . The following week , Maryse lost a championship match against Kelly by disqualification , meaning the
championship did not change hands , and won a subsequent rematch by pinfall two weeks later on June 8 .
</item 10>

<item 11>
Maryse Ouellet
In 2018 , Maryse along with The Miz will star in a reality television series titled Miz & Mrs . Maryse has appeared in four WWE video games . She made her in -
game debut at WWE Smackdown vs. Raw 2010 , later appearing in WWE Smackdown vs. Raw 2011 , WWE ' 12 , and returned in WWE 2K18 . Filmography ( edit ) Film (
edit ) Year Title Role Notes Octobre Pouilleuse Film debut 2015 Sharknado 3 : Oh Hell No !
</item 11>

<item 12>
The sources chronicle Maryse Ouellet’s WWE career and appearances from 2009–17: Raw and SmackDown storylines, Divas-title events, NXT, and a 2012 Family
Wrestling Entertainment show. After returning to WWE in 2016, she became prominent alongside husband The Miz. In 2017, they feuded with John Cena and Nikki
Bella, culminating in a WrestleMania 33 mixed-tag match that Cena and Bella won; Cena proposed to Bella
</item 12>

<item 13>
Maryse Ouellet
Following a hiatus due to the shoot of a WWE film , Maryse returned to WWE television on the June 27 episode of Raw , where she helped Miz to retain his
championship against Kane after she faked an ankle injury . After being drafted to Smackdown as part of the 2016 WWE draft which took place on July 19 , Ouellet
made her first appearance for the brand on July 26 , where she co-hosted a Miz TV segment along her husband before being interrupted by Randy Orton , who
challenged Miz to a non-title match , in which he was subsequently defeated . At Backlash , Maryse successfully helped Miz to retain the Intercontinental
Championship by spraying something at Dolph Ziggler whilst Miz distracted the referee . The following week , SmackDown General Manager Daniel Bryan announced a
rematch for the championship due Maryse 's interference at Backlash . On September 20 , Miz retained the championship over Ziggler .
</item 13>

<item 14>
Maryse Ouellet
The couple announced on September 11th episode of RAW that they are expecting their first child . On March 27 , 2018 , Maryse gave birth to their first child ,
a daughter named Monroe Sky Mizanin . In wrestling ( edit ) Finishing moves French Kiss ( Snap DDT , with theatrics ) French TKO ( Heel kick , to the back of
the opponent 's head ) Signature moves Forward Russian legsweep French Pain ( Camel clutch ) Spinning side slam backbreaker Hair - pull facebuster Leg choke
Modified sleeper hold Running knee strike , to the head of a kneeling opponent Wrestlers managed Sylvain Grenier Ryan O'Reilly Deuce ' n Domino Ted DiBiase The
Miz The Spirit Squad ( Kenny and Mikey ) The Miztourage ( Curtis Axel and Bo Dallas ) Entrance themes `` All Summer Long '' by Adam Salkeld `` Lounge Lizard ''
by Emanuel Kallins and Stephen Teller `` Pourquoi ? '' by Jim Johnston Championships and accomplishments ( edit ) Maryse is a two - time Divas Champion Pro
Wrestling Illustrated Ranked No.
</item 14>

<item 15>
Maryse Ouellet
On February 21 episode of SmackDown , Maryse was again hit by Nikki and Natalya backstage during their Falls Count Anywhere match , leading to Maryse attacking
Bella with a lead pipe and causing her to lose the match . On February 28 episode of SmackDown , during the Miz TV segment , Maryse slapped Nikki 's then real -
life boyfriend John Cena , causing Nikki to confront her . On March 7 episode of SmackDown , Maryse and Miz attacked Nikki and Cena after they won a match
against James Ellsworth and Carmella . On March 14 episode of SmackDown , after another showdown between the couples , SmackDown General Manager Daniel Bryan
announced a mixed tag team match at WrestleMania 33 . Maryse and Miz would ultimately lose in what was Maryse 's first match in over six years . On April 10 ,
Maryse was drafted to the Raw brand along with Miz as part of the `` Superstar Shake Up '' , where they made their debut on the same night dressed as Bella and
Cena , before being confronted by the Intercontinental Champion Dean Ambrose .
</item 15>

<item 16>
Maryse Ouellet
Maryse Ouellet - wikipedia Maryse Ouellet Jump to : navigation , search Maryse Ouellet Ouellet in April 2016 Birth name Maryse Ouellet ( 1983 - 01 - 21 )
January 21 , 1983 ( age 35 ) Montréal , Quebec , Canada Residence Austin , Texas , United States Spouse ( s ) The Miz ( m . 2014 ) Children Professional
wrestling career Ring name ( s ) Maryse Billed height 5 ft 8 in ( 1.73 m ) Billed weight 116 lb ( 53 kg ) Billed from Montreal , Quebec , Canada Trained by Al
Snow Dave Finlay Steve Keirn Tom Prichard Ricky Steamboat Debut August 24 , 2006 Maryse Mizanin ( / məˈriːs / ; née Ouellet ; born January 21 , 1983 ) is a
French Canadian professional wrestler , professional wrestling manager , actress , businesswoman and glamour model currently signed to WWE under the ring name
Maryse , performing on the SmackDown brand as the manager of her real - life husband The Miz .
</item 16>

<item 17>
Maryse Ouellet
On the June 6 episode of SmackDown ! , SmackDown General Manager Vickie Guerrero announced the creation of the WWE Divas Championship , and that same night the
Divas competed in a Golden Dreams match to qualify for the championship match at The Great American Bash , which was won by Natalya . On the July 4 , 2008
episode of SmackDown ! , she competed again in another Golden Dreams match to face Natalya for the championship , however she failed to win . For several weeks
, Maryse competed in six - person tag team matches with Victoria and Natalya against Cherry , Michelle McCool and Maria . She suffered a minor broken nose after
receiving a bulldog from Maria in August 2008 . Divas Champion ( 2008 -- 2010 ) ( edit ) Maryse began a rivalry with Michelle McCool in September 2008 ,
challenging her for the WWE Divas Championship at Unforgiven , and in a rematch the following week on SmackDown , but failed to win on both occasions . On the
September 23 episode of ECW , Maryse defeated McCool in a non-title match .
</item 17>

<item 18>
Maryse Ouellet
She and John Morrison were interviewed on Eurosport in the same year . She also made a special appearance on Redemption Song , which was hosted by WWE wrestler
Chris Jericho , along with Candice Michelle , Mickie James , and Eve Torres . She has also appeared in several newspaper interviews , including Tokyo Headline ,
and was on the cover of Sessions Magazine in October 2010 . In 2012 , Maryse was featured on the cover of Le Journal de Montréal , and on MDA Show of Strength
with The Miz and other celebrities . In 2015 , Ouellet had roles in Sharknado 3 : Oh Hell No ! and in Santa 's Little Helper , the latter starring Ouellet 's
husband , The Miz . In the same year , she appeared on the E ! reality television series WAGS . In 2016 , it was announced that Maryse would appear as a main
cast member on the sixth season of Total Divas , which prompted her return to WWE . In June 2017 , Maryse along with Miz were cover of the DUB Magazine with a
Jeep car .
</item 18>

<item 19>
Maryse Ouellet
On September 20 , Miz retained the championship over Ziggler . On October 9 , at No Mercy Miz lost the Intercontinental Championship to Ziggler in a title vs
career match when Maryse was banned from the ringside along with The Spirit Squad ( Kenny and Mikey ) , who was contracted by her to help Miz , ending Miz 's
reign at 188 days . On November 8 episode of SmackDown , Maryse went on to speak in Miz 's name due Miz refuse to speak with Daniel Bryan . At that night ,
Maryse accepted Bryan 's offer to Miz face Ziggler the following week for the Intercontinental Championship in the 900th episode of SmackDown . Later that night
, Bryan would state on Talking Smack that if Ziggler successfully retains his championship , The Miz and Maryse would be traded to Raw for someone else . On
November 15 at the 900th episode of SmackDown , Maryse helped Miz to win the championship for the sixth time and also retain it at Survivor Series against Sami
Zayn .
</item 19>

<item 20>
Maryse Ouellet
On June 4 , at Extreme Rules , Maryse was in Miz 's corner when he won the WWE Intercontinental Championship for the seventh time by defeating Ambrose . In
September , following her pregnancy announcement , Maryse stopped appearing on television . On January 22 , 2018 , in the Raw 25 Years special episode , Maryse
was honored as part of a segment involving women considered legends that contributed to the company 's success , including the Bella Twins , Kelly Kelly ,
Lilian Garcia , Torrie Wilson , Michelle McCool , Terri Runnels , Maria Kanellis and the Hall of Famers Jacqueline and Trish Stratus . Other media ( edit )
Maryse and Miz in July 2016 In April 2007 , she appeared alongside fellow WWE Divas Ashley , Torrie Wilson , Brooke Adams , Layla , and Kelly Kelly in Timbaland
's music video `` Throw It On Me '' featuring The Hives . Ouellet also appeared in the January 2009 issue of Muscle & Fitness , along with Eve Torres and
Michelle McCool . She and John Morrison were interviewed on Eurosport in the same year .
</item 20>
=== END ITEM id=f694c7d85fc4919e ===

=== ITEM id=b803dfd7abe0b9ae ===
Gold sentences and facts:
Sentence 0: No . Name Field Affiliation Date of Appointment Date of Retirement Roopa Ganguly Art Bharatiya Janata Party 04 - Oct - 2016 03 - Oct - 2022 Sambhaji Raje Social work Bharatiya Janata Party 07 - Jun - 2016 03 - May - 2022 Suresh Gopi Art Bharatiya Janata Party 25 - Apr - 2016 24 - Apr - 2022 Subramanian Swamy Economics Bharatiya Janata Party 25 - Apr - 2016 24 - Apr - 2022 5 Narendra Jadhav Economics Nominated 25 - Apr - 2016 24 - Apr - 2022 6 Mary Kom Sport Nominated 25 - Apr - 2016 24 - Apr - 2022 7 Swapan Dasgupta Journalism Nominated 25 - Apr - 2016 24 - Apr - 2022 8 K.T.S. Tulsi Law Nominated 25 - Feb - 2014 24 - Feb - 2020 9 K. Parasaran Law Nominated 09 - Jun - 2012 28 - Jun - 2018 10 Rekha Art Nominated 27 - Apr - 2012 26 - Apr - 2018 11 Sachin Tendulkar Social service Nominated 27 - Apr - 2012 26 - Apr - 2018 12 Anu Aga Business Nominated 27 - Apr - 2012 26 - Apr - 2018
  Fact 0.0: Roopa Ganguly's field is Art and affiliation is Bharatiya Janata Party, with appointment on 04-Oct-2016 and retirement on 03-Oct-2022.
  Fact 0.1: Sambhaji Raje's field is Social work and affiliation is Bharatiya Janata Party, with appointment on 07-Jun-2016 and retirement on 03-May-2022.
  Fact 0.2: Suresh Gopi's field is Art and affiliation is Bharatiya Janata Party, with appointment on 25-Apr-2016 and retirement on 24-Apr-2022.
  Fact 0.3: Subramanian Swamy's field is Economics and affiliation is Bharatiya Janata Party, with appointment on 25-Apr-2016 and retirement on 24-Apr-2022.
  Fact 0.4: Narendra Jadhav (No. 5) has field Economics and affiliation Nominated, with appointment on 25-Apr-2016 and retirement on 24-Apr-2022.
  Fact 0.5: Mary Kom (No. 6) has field Sport and affiliation Nominated, with appointment on 25-Apr-2016 and retirement on 24-Apr-2022.
  Fact 0.6: Swapan Dasgupta (No. 7) has field Journalism and affiliation Nominated, with appointment on 25-Apr-2016 and retirement on 24-Apr-2022.
  Fact 0.7: K.T.S. Tulsi (No. 8) has field Law and affiliation Nominated, with appointment on 25-Feb-2014 and retirement on 24-Feb-2020.
  Fact 0.8: K. Parasaran (No. 9) has field Law and affiliation Nominated, with appointment on 09-Jun-2012 and retirement on 28-Jun-2018.
  Fact 0.9: Rekha (No. 10) has field Art and affiliation Nominated, with appointment on 27-Apr-2012 and retirement on 26-Apr-2018.
  Fact 0.10: Sachin Tendulkar (No. 11) has field Social service and affiliation Nominated, with appointment on 27-Apr-2012 and retirement on 26-Apr-2018.
  Fact 0.11: Anu Aga (No. 12) has field Business and affiliation Nominated, with appointment on 27-Apr-2012 and retirement on 26-Apr-2018.

Retrieved items:
<item 1>
List of nominated members of Rajya Sabha
Kane 1953 -- 1964 14 -- Moturi Satyanarayana 1954 -- 1966 15 -- Ardeshir Ruttonji Wadia 1954 -- 1966 16 -- Bhargavram Vitthal Warerkar 1956 -- 1968 17 -- Tara
Chand 1956 -- 1968 18 -- Ajudhia Nath Khosla 1958 -- 1964 19 -- K.M. Panikkar 1959 -- 1966 20 -- Jairamdas Daulatram 1959 -- 1976 21 -- Mohanlal Saksena 1959 --
1964 22 -- Tarasankar Bandyopadhyay 1960 -- 1966 23 -- V.T. Krishnamachari 1961 -- 1967 24 -- R.R.
</item 1>

<item 2>
List of nominated members of Rajya Sabha
Narayana Reddy 1997 -- 2003 93 Mrinal Sen 1997 -- 2003 94 -- Chaudhary Harmohan Singh Yadav 1997 -- 2003 95 -- Nanaji Deshmukh 1999 -- 2005 96 Lata Mangeshkar
1999 -- 2005 97 -- Fali Nariman 1999 -- 2005 98 -- Cho Ramaswamy 1999 -- 2005 99 Hema Malini 2003 -- 2009 100 -- Bimal Jalan 2003 -- 2009 101 K.
</item 2>

<item 3>
List of nominated members of Rajya Sabha
Tulsi 2014 - 2020 125 Subramanian Swamy 2016 - 2022 126 MC Mary Kom 2016 - 2022 127 Narendra Jadhav 2016 - 2022 129 Suresh Gopi 2016 - 2022 130 -- Swapan
Dasgupta 2016 - 2022 131 -- Sambhaji Raje 2016 - 2022 132 -- Roopa Ganguly 2016 - 2022 References ( edit ) Nominated Members since 1952 Narender Kumar Current
list of Nominated Members Specific Jump up ^ `` Statewise List '' . 164.100. 47.5 . Retrieved 12 June 2016 . Jump up ^
http://164.100.47.5/Newmembers/partymemberlist.aspx ^ Jump up to : `` Statewise Retirement '' . 164.100. 47.5 . Retrieved 12 June 2016 .
</item 3>

<item 4>
Fundamental rights in India
rajyasabha.nic.in/ , Rajya Sabha . p. 5 . Archived from the original ( PDF ) on 25 April 2006 . Retrieved 2006 - 05 - 25 . Jump up ^ `` Bodhisattwa Gautam vs.
Subhra Chakraborty ; 1995 ICHRL 69 '' . www.worldlii.org , World Legal Information Institute . Retrieved 2006 - 05 - 25 . This was the case where fundamental
rights were enforced against private individuals ( date of ruling 15 December 1995 ) . Jump up ^ Kesavananda Bharati vs. The State of Kerala ; AIR 1973 S.C.
1461 , ( 1973 ) 4 SCC 225 -- In what became famously known as the `` Fundamental Rights case '' , the Supreme Court decided that the basic structure of the
Constitution of India was unamendable Jump up ^ Tayal , B.B. & Jacob , A. ( 2005 ) , Indian History , World Developments and Civics , pg .
</item 4>

<item 5>
List of nominated members of Rajya Sabha
No . Name Field Affiliation Date of Appointment Date of Retirement Roopa Ganguly Art Bharatiya Janata Party 04 - Oct - 2016 03 - Oct - 2022 Sambhaji Raje Social
work Bharatiya Janata Party 07 - Jun - 2016 03 - May - 2022 Suresh Gopi Art Bharatiya Janata Party 25 - Apr - 2016 24 - Apr - 2022 Subramanian Swamy Economics
Bharatiya Janata Party 25 - Apr - 2016 24 - Apr - 2022 5 Narendra Jadhav Economics Nominated 25 - Apr - 2016 24 - Apr - 2022 6 Mary Kom Sport Nominated 25 - Apr
- 2016 24 - Apr - 2022 7 Swapan Dasgupta Journalism Nominated 25 - Apr - 2016 24 - Apr - 2022 8 K.T.S.
</item 5>

<item 6>
List of nominated members of Rajya Sabha
Daphtary 1972 -- 1978 47 -- Habib Tanvir 1972 -- 1978 48 -- Krishna Kriplani 1974 -- 1980 49 Lokesh Chandra 1974 -- 1986 50 -- Scato Swu 1974 -- 1986 51 -- B.N.
Banerjee 1976 -- 1982 52 -- Malcolm Adiseshiah 1978 -- 1984 53 -- Fathema Ismail 1978 -- 1984 54 -- Pandurang Dharmaji Jadhav 1978 -- 1984 55 -- Bhagwati Charan
Varma 1978 -- 1984 56 Nargis Dutt 1980 -- 1986 57 Khushwant Singh 1980 -- 1986 58 -- Asima Chatterjee 1982 -- 1990 59 Sivaji Ganesan 1982 -- 1986 60 --
Hayatullah Ansari 1982 -- 1988 61 -- Madan Bhatia 1982 -- 1994 62 -- V.N.
</item 6>

<item 7>
India's Next Superstars
' ( Wo n't you welcome me ? ) Dhanjani was quite impressed with her introduction , and helped her come down the stage by lifting her up . Singh gave a sweet and
short introduction stating that her first name Naina has been used in many famous movies of Bollywood , and she would like to remain in the eyes of her audience
, just like the meaning of her name . Dhanjani at this point stopped her and made her and Gandotra play a small game ' ' Nain Matakka ' ' ( ' ' Who bats the
eyelid first . ' ' ) Singh won the game and the hearts of many in the academy . Sharma gave her introduction in the DDLJ way ' ' who ladki main deewani si ' ' (
I am that passionate girl ) and talked about her determination of carving her niche in Bollywood . She went on by saying , ' ' Hai mehnat se parhez nahin ,
shohrat ka utna craze nahin , dilon mein basne ki tamanna meri , isse age mere paas koi phrase nahin . '
</item 7>

<item 8>
List of nominated members of Rajya Sabha
164.100. 47.5 . Retrieved 12 June 2016 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=List_of_nominated_members_of_Rajya_Sabha&oldid=818220921
'' Categories : Nominated members of the Rajya Sabha Lists of members of the Rajya Sabha Talk About Wikipedia Bahasa Indonesia മലയാളം Edit links This page was
last edited on 2 January 2018 , at 08 : 46 . About Wikipedia
</item 8>

<item 9>
List of nominated members of Rajya Sabha
Tulsi Law Nominated 25 - Feb - 2014 24 - Feb - 2020 9 K. Parasaran Law Nominated 09 - Jun - 2012 28 - Jun - 2018 10 Rekha Art Nominated 27 - Apr - 2012 26 - Apr
- 2018 11 Sachin Tendulkar Social service Nominated 27 - Apr - 2012 26 - Apr - 2018 12 Anu Aga Business Nominated 27 - Apr - 2012 26 - Apr - 2018 Complete list
of nominated members of Rajya Sabha ( edit ) This is a Complete list of Members of the Rajya Sabha who have been nominated by the President . Sr. No .
</item 9>

<item 10>
Graph query row:
person: Rukmini Devi Arundale
occupation: None
relationship: MEMBER_OF
connected_to: Rajya Sabha
</item 10>

<item 11>
List of nominated members of Rajya Sabha
Setalvad 1966 -- 1972 35 G. Sankara Kurup 1968 -- 1972 36 Joachim Alva 1968 -- 1974 37 S. Nurul Hasan 1968 -- 1974 38 -- K. Ramiah 1968 -- 1974 39 -- Ganga
Sharan Sinha 1968 -- 1974 40 -- Maragatham Chandrasekhar 1970 -- 1988 41 -- Umashankar Joshi 1970 -- 1976 42 -- Rasheeduddin Khan 1970 -- 1982 43 -- Vidya
Prakash Dutt 1971 -- 1980 44 -- Abu Abraham 1972 -- 1978 45 -- Pramathanath Bishi 1972 -- 1978 46 -- C.K.
</item 11>

<item 12>
List of nominated members of Rajya Sabha
Krishnamachari 1961 -- 1967 24 -- R.R. Diwakar 1962 -- 1968 25 -- Gopal Singh 1962 -- 1968 26 -- M. Ajmal Khan 1964 -- 1972 27 -- Satyavrata Siddhantalankar
1964 -- 1968 28 Shakuntala Paranjpye 1964 -- 1970 29 -- Badri Nath Prasad 1964 -- 1970 30 -- G. Ramachandran 1964 -- 1970 31 -- M.N. Kaul 1964 -- 1972 32 --
Harivanshrai Bachchan 1966 -- 1972 33 -- Dhananjay Ramchandra Gadgil 1966 -- 1972 34 -- M.C.
</item 12>

<item 13>
List of nominated members of Rajya Sabha
Husain 1986 -- 1992 71 R.K. Narayan 1986 -- 1992 72 Ravi Shankar 1986 -- 1992 73 -- Syeda Anwara Taimur 1988 -- 1990 74 -- Sat Paul Mittal 1988 -- 1994 75 --
Bishambhar Nath Pande 1988 -- 1994 76 -- Mohammad Yunus 1989 -- 1995 77 Prakash Ambedkar 1990 -- 1996 78 Jagmohan 1990 -- 1996 79 -- Bhupinder Singh Mann 1990
-- 1996 80 -- Russi Karanjia 1991 -- 1997 81 -- Mahendra Prasad 1993 -- 1994 82 -- M. Aram 1993 -- 1999 83 Vyjayantimala Bali 1993 -- 1999 84 -- B.B.
</item 13>

<item 14>
List of nominated members of Rajya Sabha
Tiwari 1982 -- 1984 63 -- Ghulam Rasool Kar 1984 -- 1987 64 -- Tindivanam K. Ramamurthy 1984 -- 1990 65 -- H.L. Kapur 1985 -- 1988 66 Salim Ali 1985 -- 1988 67
-- Purushottam Kakodkar 1985 -- 1991 68 Ela Bhatt 1986 -- 1988 69 -- Amrita Pritam 1986 -- 1992 70 M.F. Husain 1986 -- 1992 71 R.K.
</item 14>

<item 15>
List of nominated members of Rajya Sabha
Dua 2009 -- 2015 113 -- Ashok Sekhar Ganguly 2009 -- 2015 114 -- Mani Shankar Aiyar 2010 -- 2016 115 Javed Akhtar 2010 -- 2016 116 B. Jayashree 2010 -- 2016 117
Ram Dayal Munda 2010 -- 2011 118 -- Bhalchandra Mungekar 2010 -- 2016 119 -- Mrinal Miri 2012 -- 2016 120 -- Anu Aga 2012 -- 2018 121 -- K. Parasaran 2012 --
2018 122 Rekha 2012 -- 2018 123 Sachin Tendulkar 2012 -- 2018 124 -- K.T.S.
</item 15>

<item 16>
List of nominated members of Rajya Sabha
Kasturirangan 2003 -- 2009 102 -- Narayan Singh Manaklao 2003 -- 2009 103 -- Vidya Niwas Misra 2003 -- 2009 104 -- Chandan Mitra 2003 -- 2009 105 Dara Singh
2003 -- 2009 106 Kapila Vatsyayan 2006 -- 2012 107 Ram Jethmalani 2006 -- 2009 108 -- Shobhana Bhartia 2006 -- 2012 109 Shyam Benegal 2006 -- 2012 110 M.S.
Swaminathan 2007 -- 2013 111 -- C. Rangarajan 2008 -- 2010 112 -- H.K.
</item 16>

<item 17>
List of nominated members of Rajya Sabha
Dutta 1993 -- 1999 85 -- Maulana Habibur Rahman Nomani 1993 -- 1999 86 Nirmala Deshpande 1997 -- 1999 and 2004 -- 2010 87 Shabana Azmi 1997 -- 2003 88 -- P.
Selvie Das 1997 -- 2003 89 -- Kartar Singh Duggal 1997 -- 2003 90 Kuldip Nayyar 1997 -- 2003 91 -- Raja Ramanna 1997 -- 2003 92 C.
</item 17>

<item 18>
Tuskegee Airmen
) Jewish Americans Diplomatic participation Lend - Lease Destroyers for Bases Agreement Project Hula Eleanor Roosevelt Chairwoman , Presidential Commission on
the Status of Women ( 1961 -- 1962 ) 34th First Lady of the United States ( 1933 -- 1945 ) United Nations United States delegate , United Nations General
Assembly ( 1946 -- 1952 ) United Nations Commission on Human Rights ( 1947 -- 1953 , Chairperson 1946 -- 1951 ) Universal Declaration of Human Rights Human
Rights Day First Lady of the United States `` My Day '' daily newspaper column , 1935 -- 1962 Co-Chair , Office of Civilian Defense Marian Anderson Lincoln
Memorial Concert Tuskegee Airmen flight Arthurdale and Eleanor , West Virginia American Youth Congress National Youth Administration Black Cabinet 1940
Democratic National Convention speech Women in Defense Freedom House Other events First Lady of New York Presidential Commission on the Status of Women National
Organization for Women Encampment for Citizenship Life and homes Val - Kill National Historic Site Val - Kill Industries Campobello home Franklin D.
</item 18>

<item 19>
List of nominated members of Rajya Sabha
List of nominated members of Rajya Sabha - wikipedia List of nominated members of Rajya Sabha Jump to : navigation , search For other uses , see Member of
Parliament ( India ) . As per the Fourth Schedule ( Articles 4 ( 1 ) and 80 ( 2 ) ) of the Constitution of India , 12 members are nominated by President for
term of six years for their contributions to art , literature , science , and social services . Current nominated members of Rajya Sabha ( edit ) This is a
Current list of Members of the Rajya Sabha who have been nominated by the President . No .
</item 19>

<item 20>
List of nominated members of Rajya Sabha
Sr. No . Image Name Tenure -- Alladi Krishnaswamy Iyer 1952 -- 1953 Satyendranath Bose 1952 -- 1960 Prithviraj Kapoor 1952 -- 1960 -- Jagadisan Mohandas
Kumarappa 1952 -- 1954 5 -- Kalidas Nag 1952 -- 1954 6 Rukmini Devi Arundale 1952 -- 1962 7 -- N.R. Malkani 1952 -- 1962 8 -- Sahib Singh Sokhey 1952 -- 1956 9
-- Zakir Hussain 1952 -- 1962 10 -- Maithili Sharan Gupt 1952 -- 1964 11 -- Kakasaheb Kalelkar 1952 -- 1964 12 -- Radha Kumud Mukherjee 1952 -- 1958 13 P.V.
</item 20>
=== END ITEM id=b803dfd7abe0b9ae ===
