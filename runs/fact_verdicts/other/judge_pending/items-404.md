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

=== ITEM id=2e7e68ba241fc1ee ===
Gold sentences and facts:
Sentence 0: Samantha Marie Sprackling (born 3 June 1968, Lagos, Nigeria) more commonly known as Saffron, is a singer, songwriter, actress and the lead singer of the electronica band Republica.
  Fact 0.0: Samantha Marie Sprackling was born on 3 June 1968.
  Fact 0.1: Samantha Marie Sprackling was born in Lagos, Nigeria.
  Fact 0.2: Samantha Marie Sprackling is more commonly known as Saffron.
  Fact 0.3: Samantha Marie Sprackling is a singer.
  Fact 0.4: Samantha Marie Sprackling is a songwriter.
  Fact 0.5: Samantha Marie Sprackling is an actress.
  Fact 0.6: Samantha Marie Sprackling is the lead singer of the electronica band Republica.
Sentence 1: Myles Richard Kennedy (born Myles Richard Bass; November 27, 1969) is an American musician, singer, and songwriter, best known as the lead vocalist and rhythm guitarist of the rock band Alter Bridge, and as the lead vocalist in guitarist Slash's backing band, known as Myles Kennedy and the Conspirators.
  Fact 1.0: Myles Richard Kennedy was born Myles Richard Bass.
  Fact 1.1: Myles Richard Kennedy was born on November 27, 1969.
  Fact 1.2: Myles Richard Kennedy is an American musician.
  Fact 1.3: Myles Richard Kennedy is an American singer.
  Fact 1.4: Myles Richard Kennedy is an American songwriter.
  Fact 1.5: Myles Richard Kennedy is best known as the lead vocalist and rhythm guitarist of the rock band Alter Bridge.
  Fact 1.6: Myles Richard Kennedy is the lead vocalist in guitarist Slash's backing band.
  Fact 1.7: Slash's backing band is known as Myles Kennedy and the Conspirators.
Sentence 2:  A former guitar instructor from Spokane, Washington, he has worked as a session musician and songwriter, making both studio and live appearances with several artists, and has been involved with several projects throughout his career.
  Fact 2.0: Myles Richard Kennedy is a former guitar instructor.
  Fact 2.1: Myles Richard Kennedy is from Spokane, Washington.
  Fact 2.2: Myles Richard Kennedy has worked as a session musician.
  Fact 2.3: Myles Richard Kennedy has worked as a songwriter.
  Fact 2.4: Myles Richard Kennedy has made studio appearances with several artists.
  Fact 2.5: Myles Richard Kennedy has made live appearances with several artists.
  Fact 2.6: Myles Richard Kennedy has been involved with several projects throughout his career.

Retrieved items:
<item 1>
Myles Kennedy
Myles Richard Kennedy (born Myles Richard Bass; November 27, 1969) is an American musician, singer, and songwriter, best known as the lead vocalist and rhythm
guitarist of the rock band Alter Bridge, and as the lead vocalist in guitarist Slash's backing band, known as Myles Kennedy and the Conspirators.

 A former guitar instructor from Spokane, Washington, he has worked as a session musician and songwriter, making both studio and live appearances with several
artists, and has been involved with several projects throughout his career.
</item 1>

<item 2>
Graph query row:
person: Myles Kennedy
occupation: ['rock musician', 'guitarist', 'frontman']
associated_with: Cosmic Dust
role: None
</item 2>

<item 3>
Saffron (singer)
Samantha Marie Sprackling (born 3 June 1968, Lagos, Nigeria) more commonly known as Saffron, is a singer, songwriter, actress and the lead singer of the
electronica band Republica.

 She also performed in London's "Starlight Express" for two years, appeared in the music video for the Chesney Hawkes hit, "The One and Only", and as a dancer
in the music video for N-Joi's single, "Mindflux".
</item 3>

<item 4>
Ted Kooshian
Ted Kooshian (born October 8, 1961) is an American jazz pianist, keyboardist, and composer, who has performed with Aretha Franklin, Chuck Berry, Marvin
Hamlisch, Sarah Brightman, Il Divo, and Blood, Sweat, and Tears.

 Kooshian has played in many Broadway pit orchestras, and has been a member of the Ed Palermo Big Band since 1994.

 Originally from San Jose, California, Kooshian has been performing since the 1980s.
</item 4>

<item 5>
Bent to Fly
"Bent to Fly" is a song by American hard rock guitarist Slash, featuring vocalist Myles Kennedy and backing band The Conspirators.

 Written by Slash and Kennedy, it was released as the second single from the guitarist's third solo album (the second with Kennedy and The Conspirators), "World
on Fire".

 The song was used as the theme song for the 2014 National Rugby League Finals series, and Slash performed the song live at ANZ Stadium as pre-show
entertainment for the league's grand final that year.
</item 5>

<item 6>
Daron Malakian
Daron Vartan Malakian (Armenian: Տարօն/Տարոն Վարդան Մալաքեան, born July 18, 1975) is an Armenian–American singer-songwriter, multi-instrumentalist, and record
producer.

 He is best known as the guitarist, songwriter and second vocalist of the rock band System of a Down and as the lead vocalist, lead guitarist and songwriter of
the band Scars on Broadway.

 Like the rest of the Hollywood-based band System of a Down, he is of Armenian ancestry, but he is the only member to have been born in the United States.

 Daron Malakian is known for his distinctive playing and is ranked 40th in Loudwire's list of "Top 50 Hard Rock + Metal Guitarists Of All Time" and #11 in
MusicRadar's poll, "The 20 Greatest Metal Guitarists Ever".

 He is placed 30th in Guitar World's List of The 100 Greatest Heavy Metal Guitarists of All Time.
</item 6>

<item 7>
The Halo Method
The Halo Method Is an American rock supergroup, formed in 2012 in Hollywood, California.

 It consisted of guitarist Ben Moody (We Are the Fallen, ex-Evanescence), drummer Miles McPherson, vocalist Lukas Rossi (ex-Rock Star Supernova, ex-Daylight
Division) and bassist Josh Newell (ex-In This Moment).
</item 7>

<item 8>
Cosmic Dust (band)
Cosmic Dust, also known as the Cosmic Dust Fusion Band, is an instrumental jazz band formed in 1990 by Jim Templeton.

 The band was the first well-known group that guitarist Myles Kennedy played in.

 The original lineup consisted of Jim Templeton on keyboard, Gary Edighoffer on saxophone, Clipper Anderson on double bass, Myles Kennedy on guitar, and Scott
Reusser on drums.

 Kennedy eventually left the band and went on to become the lead vocalist/lead guitarist for a jazz fusion group called Citizen Swing and later an alternative
rock band called The Mayfield Four.

 Kennedy is now fronting and playing guitar for the hard rock/alternative metal band Alter Bridge, which he helped form with Creed members Mark Tremonti, Scott
Phillips, and Brian Marshall in 2004, and is also the lead vocalist for Slash's solo band on tour.
</item 8>

<item 9>
Mike Byrne (musician)
Michael William Byrne (born February 6, 1990) is a drummer who was a member of the band The Smashing Pumpkins.

 When Pumpkins frontman Billy Corgan called for rehearsals to replace Jimmy Chamberlin, Byrne auditioned and was chosen out of thousands of applicants.

 He played drums in Sky Saxon tribute band Spirits in the Sky for 6 shows in August 2009, along with Corgan, Kerry Brown, Kevin Dippold, Mark Tulin, Linda
Strawberry, Ysanne Spevack, Mark Weitz, and Dave Navarro, and also performs drums on the ongoing Pumpkins 44-song project, "Teargarden by Kaleidyscope".

 As a part of "Teargarden", Mike contributed drumming duties on "Oceania", the Pumpkins' eighth full-length album.

 On April 17, 2010, Byrne played his first show under the Smashing Pumpkins moniker in celebration of Record Store Day.
</item 9>

<item 10>
Rock Star Supernova
Rock Star Supernova was a reality television-formed supergroup consisting of drummer Tommy Lee (Mötley Crüe), bassist Jason Newsted (ex-Metallica), guitarist
Gilby Clarke (ex-Guns N' Roses) and singer Lukas Rossi.

 The band was formed during the second season of the Rock Star Reality TV series which was called .
</item 10>

<item 11>
Myles Kennedy discography
The full discography of rock musician Myles Kennedy consists of eleven studio albums, two concert films, four live albums, two extended plays, and thirteen
singles in total, in addition to eleven studio tracks that he has appeared on as a featured artist, one of which was a single.

 Born in Boston on November 27, 1969, Kennedy is currently a member of the rock band Alter Bridge, with whom he has released four studio albums, two concert
films, and several singles.

 He is also the frontman of Slash's touring group, and with Slash he has released a live album, "Live in Manchester", the first of a series of live albums
released throughout the summer of 2010, and "", another live album released in 2011.

 In 2012, he released a collaboration studio album with Slash titled "Apocalyptic Love", which is billed to Slash featuring Myles Kennedy and the Conspirators,
as well as the 2014 followup titled "World on Fire".

 With The Mayfield Four, he released two studio albums, two extended plays, and four singles; with Citizen Swing, two studio albums; and with Cosmic Dust, one
studio album.
</item 11>

<item 12>
World on Fire World Tour
The World on Fire World Tour is the third concert tour by lead guitarist Slash as a solo artist, which started in July 2014 and was scheduled to resume in late
2015, in support of Slash's third solo album "World on Fire".

 The tour features the same backing band that performed with Slash during his two last tours, billed as "Slash featuring Myles Kennedy and The Conspirators",
featuring Myles Kennedy handling lead vocal, bassist Todd Kerns, drummer Brent Fitz and rhythm guitarist Frank Sidoris.
</item 12>

<item 13>
World on Fire (Slash song)
"World on Fire" is a song by American hard rock guitarist Slash, featuring vocalist Myles Kennedy and backing band The Conspirators.

 Written by Slash and Kennedy, it is the title track of the guitarist's third solo album (the second with Kennedy and The Conspirators) "World on Fire".

 Released as the album's lead single, "World on Fire" topped the US "Billboard" Mainstream Rock Songs chart.
</item 13>

<item 14>
Orpheo McCord
Orpheo McCord (born 1979) is an American drummer and percussionist.

 He is an original member of Edward Sharpe and the Magnetic Zeros, and a former member of The Fall, Fool's Gold and Cass McCombs.
</item 14>

<item 15>
Apocalyptic Love World Tour
The Apocalyptic Love World Tour is the second concert tour by ex-Guns N' Roses lead guitarist Slash as a solo artist.

 The tour features the same backing band that toured with Slash during his first solo tour, though this time the act is billed as "Slash featuring Myles Kennedy
and The Conspirators".

 The tour is in support of Slash's second solo album "Apocalyptic Love", which features Myles Kennedy handling lead vocal duties on all songs, as well as his
touring band members: bassist Todd Kerns, drummer Brent Fitz and rhythm guitarist Frank Sidoris.
</item 15>

<item 16>
Let Rock Rule Tour
The Let Rock Rule Tour was a concert tour by American hard rock band Aerosmith that featured Slash (with Myles Kennedy and the Conspirators) as the opening act.

 The tour sent both acts to various locations across North America from July to September 2014 and included two festival concerts and eighteen regular concerts.

 In addition, Aerosmith performed a private show in the middle of the tour.

 Slash with Myles Kennedy & the Conspirators did not perform at Rock Fest in Wisconsin or at the private show, but performed at all of the other concerts.
</item 16>

<item 17>
M. G. Kelly
Gary Sinclair (born 1952 in Ada, Oklahoma), known professionally as Michael Gary “M.G.” Kelly and Machine Gun Kelly, is an American actor, disc jockey and radio
personality.

 In addition to hosting several radio programs over the years, Kelly has held several acting roles as a disc jockey; also, he has served as an offstage
announcer on two game shows.
</item 17>

<item 18>
Roy Khan
Roy Sætre Khantatat (born March 12, 1970), is a Norwegian singer-songwriter.

 Commonly known as Roy Khan or simply Khan, he was the lead vocalist for the symphonic power metal band Kamelot from 1997 to his departure in 2011.

 He co-wrote most of Kamelot's songs with the band's guitarist and founder Thomas Youngblood during his tenure.

 Prior to joining Kamelot, Khan was lead singer for the Norwegian progressive metal band Conception from 1991 until 1997 when they disbanded.
</item 18>

<item 19>
List of songs recorded by Myles Kennedy
Myles Kennedy is an American rock musician.

 Born in Boston, Massachusetts, he originally began his musical career in Spokane, Washington as the guitarist in jazz band Cosmic Dust.

 After recording 1991's "Journey", he left to form alternative rock band Citizen Swing in 1992.

 The group released two albums, 1992's "Cure Me with the Groove" and 1996's "Deep Down", on both of which Kennedy was co-credited for songwriting.

 Kennedy's next band was The Mayfield Four, which he co-founded with guitarist Craig Johnson, bassist Marty Meisner and drummer Zia Uddin in 1996.

 The frontman wrote most of the material on the band's 1998 debut "Fallout" and all of the songs on 2001's "Second Skin".
</item 19>

<item 20>
Myron (duo)
Myron is a Swiss pop-rock duo based singing in English language and made up of lead singer Emanuel "Manu" Gut (also widely known by his stage name Manu-L) and
songwriter, guitarist and bass player Chris Haffner.

 The two met while working as studio musicians and they formed the band in 2003, in Basel, Switzerland.

 The band signed with Columbia Records of Sony BMG in 2007, and has released four albums and a number of singles that charted in Switzerland, with the single
"One Step Closer" being their biggest hit.

 The duo's sound is primarily soft contemporary rock with a definite melodic twist, and soul and pop/country influences.

 The duo that performs its concerts with a full live band including drummer, guitarist and keyboardist is signed to the Columbia Records label, part of Sony
Music Entertainment.
</item 20>
=== END ITEM id=2e7e68ba241fc1ee ===

=== ITEM id=87f55d4c61bb3008 ===
Gold sentences and facts:
Sentence 0: Maximillian Oppenheimer (6 May 1902 – 26 March 1957), known as Max Ophüls (] ), was a German-born film director who worked in Germany (1931–1933), France (1933–1940 and 1950–1957), and the United States (1947–1950).
  Fact 0.0: Maximillian Oppenheimer was born on 6 May 1902.
  Fact 0.1: Maximillian Oppenheimer died on 26 March 1957.
  Fact 0.2: Maximillian Oppenheimer was known as Max Ophüls.
  Fact 0.3: Max Ophüls was a German-born film director.
  Fact 0.4: Max Ophüls worked in Germany from 1931 to 1933.
  Fact 0.5: Max Ophüls worked in France from 1933 to 1940.
  Fact 0.6: Max Ophüls worked in France from 1950 to 1957.
  Fact 0.7: Max Ophüls worked in the United States from 1947 to 1950.
Sentence 1: Shirley Clarke (October 2, 1919 – September 23, 1997) was an American experimental and independent filmmaker.
  Fact 1.0: Shirley Clarke was born on October 2, 1919.
  Fact 1.1: Shirley Clarke died on September 23, 1997.
  Fact 1.2: Shirley Clarke was an American experimental filmmaker.
  Fact 1.3: Shirley Clarke was an American independent filmmaker.

Retrieved items:
<item 1>
Alain Jessua
Alain Jessua (born 16 January 1932) is a French film director and screenwriter.

 He directed ten films between 1956 and 1997.

 He worked as assistant director for Jacques Becker on the set of "Casque d'or", with Max Ophüls for "Madame de..." and "Lola Montès" and with Marcel Carné on
"Wasteland". "

Léon la lune" his first short film won the influential Prix Jean Vigo in 1957.

 He directed first feature film in 1963 "La vie à l'envers" that won Best First Film at Venice Film Festival, in 1964.
</item 1>

<item 2>
Elmer Clifton
Elmer Clifton (March 14, 1890 – October 15, 1949) was an American writer, director and actor from the early silent days.

 A collaborator of D.W. Griffith, he appeared in "The Birth of a Nation" (1915) and "Intolerance" (1916) before giving up acting in 1917 to concentrate on work
behind the camera, with Griffith and Joseph Henabery as his mentors.

 His first feature-length solo effort as a director was "The Flame of Youth" with Jack Mulhall.
</item 2>

<item 3>
Marcel Ophüls
Marcel Ophuls (] ; born 1 November 1927) is a documentary film maker and former actor, best known for his films "The Sorrow and the Pity" and "".
</item 3>

<item 4>
Sarajevo (1940 French film)
Sarajevo (French:De Mayerling à Sarajevo) is a 1940 French historical film directed by Max Ophüls and starring Edwige Feuillère, John Lodge and Aimé Clariond.

 Beginning in the aftermath of the Mayerling Incident the film portrays the love affair and marriage between Archduke Franz Ferdinand of Austria and Sophie,
Duchess of Hohenberg, leading up to their eventual assassination in 1914 in events that triggered the First World War.

 The film was not a commercial or critical success.

 Following the German occupation of France the film was banned, and Ophüls fled into exile for the second time.
</item 4>

<item 5>
The Sorrow and the Pity
The Sorrow and the Pity (French: Le Chagrin et la Pitié ) is a two-part 1969 documentary film by Marcel Ophüls about the collaboration between the Vichy
government and Nazi Germany during World War II.

 The film uses interviews with a German officer, collaborators, and resistance fighters from Clermont-Ferrand.

 They comment on the nature of and reasons for collaboration.

 The reasons include antisemitism, anglophobia, fear of Bolsheviks and Soviet invasion, the desire for power, and simple caution.
</item 5>

<item 6>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 6>

<item 7>
The Merry Heirs
The Merry Heirs (German: Lachende Erben) is a 1933 German comedy film directed by Max Ophüls and starring Heinz Rühmann, Max Adalbert, Lien Deyers and Friedrich
Ettel.

 The premiere was on 6 March 1933.
</item 7>

<item 8>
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
</item 8>

<item 9>
Oswalt Kolle
Oswalt Kolle (2 October 1928, Kiel – 24 September 2010, Amsterdam) was a German sex educator, who became famous during the late 1960s and early 1970s for his
numerous pioneering books and films on human sexuality.

 His work was translated into all major languages, while his films found an audience of 140 million worldwide.

 In his 1997 book "Open to Both Sides" he came out as bisexual.

 He was awarded the Magnus Hirschfeld Medal in 2000.
</item 9>

<item 10>
Lois Weber
Lois Weber (June 13, 1879 – November 13, 1939) was an American silent film actress, screenwriter, producer, and director, who is considered "the most important
female director the American film industry has known", and "one of the most important and prolific film directors in the era of silent films".

 Film historian Anthony Slide asserts that: "Along with D.W. Griffith, Weber was the American cinema's first genuine auteur, a filmmaker involved in all aspects
of production and one who utilized the motion picture to put across her own ideas and philosophies."
</item 10>

<item 11>
Max Ophüls
Maximillian Oppenheimer (6 May 1902 – 26 March 1957), known as Max Ophüls (] ), was a German-born film director who worked in Germany (1931–1933), France
(1933–1940 and 1950–1957), and the United States (1947–1950).

 He made nearly 30 films, the latter ones being especially notable: "La Ronde" (1950), "Le Plaisir" (1952), "The Earrings of Madame de..." (1953) and "Lola
Montès" (1955).
</item 11>

<item 12>
Maya Deren
Maya Deren (April 29, 1917 – October 13, 1961), born Eleanora Derenkowskaia (Russian: Элеоно́ра Деренко́вская ), was a Russian-American filmmaker and one of the
most important American experimental filmmakers and entrepreneurial promoters of the avant-garde in the 1940s and 1950s.

 Deren was also a choreographer, dancer, film theorist, poet, lecturer, writer and photographer.
</item 12>

<item 13>
Shirley Clarke
Shirley Clarke (October 2, 1919 – September 23, 1997) was an American experimental and independent filmmaker.

 She was also a director and editor to many famous works.
</item 13>

<item 14>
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
</item 14>

<item 15>
Jacques Natanson
French writer Jacques Natanson (15 May 1901 – 19 May 1975) first became involved in the movies in 1929 when one of his plays was adapted for the screen.

 He enjoyed a fruitful collaboration with Max Ophüls, on such films as "La Ronde" (1951, earning an Academy Award nomination), "Le Plaisir" (1952) and "Lola
Montès" (1955).
</item 15>

<item 16>
Woman's film
The woman's film is a film genre which includes women-centered narratives, female protagonists and is designed to appeal to a female audience.

 Woman's films usually portray "women's concerns" such as problems revolving around domestic life, the family, motherhood, self-sacrifice, and romance.

 These films were produced from the silent era through the 1950s and early 1960s, but were most popular in the 1930s and 1940s, reaching their zenith during
World War II.

 Although Hollywood continued to make films characterized by some of the elements of the traditional woman's film in the second half of the 20th century, the
term itself disappeared in the 1960s.

 The work of directors George Cukor, Douglas Sirk, Max Ophüls, and Josef von Sternberg has been associated with the woman's film genre.

 Joan Crawford, Bette Davis, and Barbara Stanwyck were some of the genre's most prolific stars.
</item 16>

<item 17>
The Exile (1947 film)
The Exile (1947) is a adventure romantic film directed by Max Ophüls, and produced, written by, and starring Douglas Fairbanks, Jr..

 Rita Corday (billed as "Paule Croset") played the romantic interest.

 According to Robert Osborne, the primary host of Turner Classic Movies, María Montez had a stipulation in her contract that she had to have top billing in any
film in which she appeared, so her name comes first in the opening credits, despite her secondary role.

 The movie is based on the novel "His Majesty, the King: A Romantic Love Chase of the Seventeenth Century" by Cosmo Hamilton.
</item 17>

<item 18>
The Earrings of Madame de…
The Earrings of Madame de… (French: Madame de… ] ) is a 1953 drama film directed by Max Ophüls, adapted from Louise Leveque de Vilmorin's period novel by
Ophüls, Marcel Archard and Annette Wadement.

 The film is considered a masterpiece of the 1950s French cinema.

 Andrew Sarris called it "the most perfect film ever made".

 Ophüls said the story's construction attracted him, stating "there is always the same axis around which the action continually turns like a carousel.

 A tiny, scarcely visible axis: a pair of earrings."
</item 18>

<item 19>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 19>

<item 20>
Lev Kuleshov
Lev Vladimirovich Kuleshov (Russian: Лев Влади́мирович Кулешо́в ; 13 January [O.S. 1 January] 1899 – 29 March 1970) was a Russian and Soviet filmmaker and film
theorist, one of the founders of the world's first film school, the Moscow Film School.

 He was given the title People's Artist of the RSFSR in 1969.

 He was intimately involved in development of the style of film making known as Soviet montage, especially it's psychological underpinning, including the use of
editing and the cut to emotionally influence the audience, a principle known as the Kuleshov effect.

 He also developed the theory of creative geography, which is the use of the action around a cut to connect otherwise disparate settings into a cohesive
narrative.
</item 20>
=== END ITEM id=87f55d4c61bb3008 ===

=== ITEM id=5daaef396d60510b ===
Gold sentences and facts:
Sentence 0: Celebrity Notability ( known for ) Professional partner Status Trista Sutter Reality television star Louis Van Amstel Eliminated 1st on June 8 , 2005 Evander Holyfield Professional boxer Edyta Sliwinska Eliminated 2nd on June 15 , 2005 Rachel Hunter Supermodel & actress Jonathan Roberts Eliminated 3rd on June 22 , 2005 Joey McIntyre New Kids on the Block singer Ashly DelGrosso Third place on June 29 , 2005 John O'Hurley Actor & game show host Charlotte Jorgensen Runner - up on July 6 , 2005 Kelly Monaco Actress Alec Mazo Winner on July 6 , 2005
  Fact 0.0: Trista Sutter is known for being a reality television star.
  Fact 0.1: Trista Sutter's professional partner is Louis Van Amstel.
  Fact 0.2: Trista Sutter was eliminated 1st on June 8, 2005.
  Fact 0.3: Evander Holyfield is a professional boxer.
  Fact 0.4: Evander Holyfield's professional partner is Edyta Sliwinska.
  Fact 0.5: Evander Holyfield was eliminated 2nd on June 15, 2005.
  Fact 0.6: Rachel Hunter is a supermodel and actress.
  Fact 0.7: Rachel Hunter's professional partner is Jonathan Roberts.
  Fact 0.8: Rachel Hunter was eliminated 3rd on June 22, 2005.
  Fact 0.9: Joey McIntyre is a New Kids on the Block singer.
  Fact 0.10: Joey McIntyre's professional partner is Ashly DelGrosso.
  Fact 0.11: Joey McIntyre finished in third place on June 29, 2005.
  Fact 0.12: John O'Hurley is an actor and game show host.
  Fact 0.13: John O'Hurley's professional partner is Charlotte Jorgensen.
  Fact 0.14: John O'Hurley finished as runner-up on July 6, 2005.
  Fact 0.15: Kelly Monaco is an actress.
  Fact 0.16: Kelly Monaco's professional partner is Alec Mazo.
  Fact 0.17: Kelly Monaco was the winner on July 6, 2005.

Retrieved items:
<item 1>
Dancing with the Stars (U.S. season 1)
8 , 9 ) Freestyle `` I Am What I Am '' -- Gloria Gaynor Dance chart ( edit ) Highest scoring dance Lowest scoring dance Couple 5 6 Kelly and Alec Waltz Rumba
Jive Samba Viennese Waltz Foxtrot Paso doble Samba Freestyle John and Charlotte Cha - cha - cha Quickstep Tango Samba Viennese Waltz Foxtrot Paso doble
Quickstep Freestyle Joey and Ashly Cha - cha - cha Quickstep Jive Samba Viennese Waltz Foxtrot Paso doble Rachel and Jonathan Waltz Rumba Tango Samba Viennese
Waltz Evander and Edyta Cha - cha - cha Quickstep Jive Trista and Louis Waltz Rumba References ( edit ) Jump up ^ Associated Press ( 2005 - 06 - 08 ) . `` '
Dancing With the Stars ' Debuts in 2nd Place '' . FoxNews . Retrieved 2009 - 05 - 06 . Jump up ^ Maynard , John ( 2005 - 07 - 13 ) .
</item 1>

<item 2>
Dancing with the Stars (U.S. season 1)
Couples Highest Scoring Dances Lowest Scoring Dances Kelly & Alec Freestyle ( 30 ) Waltz ( 13 ) John & Charlotte Foxtrot , Paso doble , Quickstep & Freestyle (
27 ) Cha - cha - cha ( 20 ) Joey & Ashly Paso doble ( 25 ) Cha - cha - cha , Samba and Foxtrot ( 20 ) Rachel & Jonathan Tango ( 26 ) Waltz ( 20 ) Evander &
Edyta Cha - cha - cha ( 18 ) Jive ( 13 ) Trista & Louis Rumba ( 19 ) Waltz ( 18 ) Weekly scores and songs ( edit ) Unless indicated otherwise , individual
judges scores given in the charts below ( given in parentheses ) are listed in this order from left to right : Carrie Ann Inaba , Len Goodman , Bruno Tonioli .
Week 1 ( edit ) Running order Couple Score Dance Music Joey & Ashly 20 ( 7 , 7 , 6 ) Cha - cha - cha `` Crazy in Love '' -- Beyoncé Rachel & Jonathan 20 ( 7 , 6
,
</item 2>

<item 3>
Dancing on Ice
N / A Todd Sand Kelly Holmes N / A Alexandra Schauman N / A Dr. Hilary Jones Dominic Cork Sam Nixon N / A Todd Carty N / A Tamara Sharp Andi Peters N / A Olga
Sharutenko John Barrowman N / A Keith Chegwin N / A Matej Silecky N / A Brooke Vincent Jenna Smith N / A Luke Campbell N / A Katie Stainsby N / A Vanilla Ice N
/ A Gary Lucy N / A Nina Ulanova N / A Steven Arnold Matthew Wolfenden N / A Kyran Bracken N / A Doug Webster Andrea McLean N / A Daniel Whiston Gaynor Faye
Emily Symons Linda Lusardi Roxanne Pallett Hayley Tamaddon Kerry Katona Jennifer Ellison Beth Tweddle Hayley Tamaddon Cheryl Baker Stuart Widdall N / A Coleen
Nolan Tana Ramsay N / A Michael Zenezini N / A Chloe Madeley N / A Lauren Goodger N / A Required elements From Series 1 to 8 , there was an element that the
skaters were required to perform as part of their routines .
</item 3>

<item 4>
Dancing on Ice
Daniel Whiston Robin Cousins Karen Barber Nicky Slater Jason Gardiner Emma Bunton Michael Ball ( week 6 ) Angela Rippon ( week 7 ) 6 9 January 2011 27 March
2011 16 Sam Attwater Brianne Delcourt Robin Cousins Jason Gardiner Emma Bunton N / A 7 8 January 2012 25 March 2012 15 Matthew Wolfenden Nina Ulanova Phillip
Schofield Christine Bleakley Robin Cousins Louie Spence Katarina Witt 8 6 January 2013 10 March 2013 12 10 Beth Tweddle Daniel Whiston Robin Cousins Karen
Barber Jason Gardiner Ashley Roberts 9 5 January 2014 9 March 2014 14 Ray Quinn Maria Filippov Nicky Slater ( weeks 6 & 7 ) 10 7 January 2018 11 March 2018 12
Jake Quickenden Vanessa Bauer Phillip Schofield Holly Willoughby Jordan Banjo ( Backstage ) Christopher Dean Jayne Torvill Jason Gardiner Ashley Banjo N / A
Presenters , judges and coaches Presenters gallery Phillip Schofield ( 2006 -- 2014 ,
</item 4>

<item 5>
Dancing with the Stars (U.S. season 1)
Dancing with the Stars ( U.S. season 1 ) - wikipedia Dancing with the Stars ( U.S. season 1 ) Jump to : navigation , search Dancing with the Stars ( season 1 )
Country of origin United States No. of episodes 8 Release Original network ABC Original release June 1 -- July 6 , 2005 Additional information Celebrity winner
Kelly Monaco Professional winner Alec Mazo Season chronology Next → Season 2 The first season of Dancing with the Stars ( U.S. ) debuted on ABC on June 1 , 2005
. Six celebrities were paired with six professional ballroom dancers . Tom Bergeron and Lisa Canning were the hosts for this season . The judges were Carrie Ann
Inaba , Len Goodman , and Bruno Tonioli . The premiere drew over 13 million viewers , the second biggest summer debut ever for an American reality series after
Survivor . The second week climbed to 15 million viewers , and the show climbed to No. 1 in the summer 2005 TV season ratings , where it remained for the
remainder of the season . The season finale aired July 6 , 2005 .
</item 5>

<item 6>
Dancing on Ice
The contestants for the first series were : Celebrity Known for Professional partner Status Tamara Beckwith Socialite Sergey Malyshev Eliminated 1st Andi Peters
TV presenter Tamara Sharp Eliminated 2nd Andrea McLean TV presenter Doug Webster Eliminated 3rd John Barrowman Actor & singer Olga Sharutenko Eliminated 4th
Sean Wilson Actor Marika Humphreys Eliminated 5th Kelly Holmes Olympic middle distance runner Todd Sand Eliminated 6th David Seaman Retired footballer Pam
O'Connor Eliminated 7th Bonnie Langford Actress Matt Evers Third place Stefan Booth Actor & singer Kristina Lenko Runner - up Gaynor Faye Actress Daniel Whiston
Winner Series 2 ( 2007 ) Main article : Dancing on Ice ( series 2 ) The second series began on Saturday 20 January 2007 . In it , 11 celebrities competed ,
compared to ten in the first series . The final was held on Saturday 17 March 2007 . Phillip Schofield and Holly Willoughby returned to co-present , while Nicky
Slater , Jason Gardiner , Karen Barber and Robin Cousins returned to The Ice Panel .
</item 6>

<item 7>
Dancing with the Stars (U.S. season 1)
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 7>

<item 8>
Dancing with the Stars (U.S. season 1)
Rank by average Place Couple Total Number of dances Average John & Charlotte 199 8 24.9 Rachel & Jonathan 95 23.8 Kelly & Alec 179 8 22.4 Joey & Ashly 128 6
21.3 5 6 Trista & Louis 37 18.5 6 5 Evander & Edyta 45 15.0 Pro 's average chart ( edit ) Rank by average Place Couple Average Charlotte Jorgensen 24.9 6 Louis
van Amstel 21.8 Alec Mazo 20.6 Jonathan Roberts 19.4 5 5 Edyta Sliwinska 19.1 6 Ashly DelGrosso 16.
</item 8>

<item 9>
Dancing with the Stars (U.S. season 1)
They finished third . Scoring chart ( edit ) Couple Place 1 + 2 5 6 Kelly & Alec 13 17 30 21 26 22 + 25 = 47 25 + 30 = 55 John & Charlotte 20 26 46 24 21 27 +
27 = 54 27 + 27 = 54 Joey & Ashly 20 21 41 22 20 20 + 25 = 45 Rachel & Jonathan 20 24 44 26 25 Evander & Edyta 5 18 14 32 13 Trista & Louis 6 18 19 37 indicates
the eliminated couple that week indicates the returning couple that was last to be called safe indicates the winning couple indicates the runner - up couple
indicates the third place couple Red numbers indicate the couples with the lowest score for each week Green numbers indicate the couples with the highest score
for each week Average chart ( edit ) This table only counts for dances scored on a traditional 30 - point scale . Rank by average Place Couple Total Number of
dances Average John & Charlotte 199 8 24.
</item 9>

<item 10>
Dancing with the Stars (U.S. season 1)
1 6 Ashly DelGrosso 16.7 Highest and lowest scoring performances ( edit ) Dance Celebrity Highest score Celebrity Lowest score Cha - cha - cha John O'Hurley
Joey McIntyre 20 Evander Holyfield 18 Waltz Rachel Hunter 20 Kelly Monaco 13 Rumba Rachel Hunter 24 Kelly Monaco 17 Quickstep John O'Hurley 27 Evander Holyfield
14 Jive Joey McIntyre 22 Evander Holyfield 13 Tango Rachel Hunter 26 John O'Hurley 24 Samba Kelly Monaco 26 Joey McIntyre 20 Paso doble John O'Hurley 27 Kelly
Monaco Joey McIntyre 25 Foxtrot John O'Hurley 27 Joey McIntyre 20 Freestyle Kelly Monaco 30 John O'Hurley 27 Trista Sutter is the only star to not land on this
list Couples ' highest and lowest scoring performances ( edit ) According to the traditional 30 - point scale .
</item 10>

<item 11>
Dancing with the Stars (U.S. season 1)
The season finale aired July 6 , 2005 . Contents ( hide ) 1 Couples 2 Scoring chart 2.1 Average chart 2.2 Pro 's average chart 3 Highest and lowest scoring
performances 4 Couples ' highest and lowest scoring performances 5 Weekly scores and songs 5.1 Week 1 5.2 Week 2 5.3 Week 3 5.4 Week 4 5.5 Week 5 5.6 Week 6 :
Finale 5.7 Dance off 6 Dance chart 7 References 8 External links Couples ( edit ) This section does not cite any sources . Please help improve this section by
adding citations to reliable sources . Unsourced material may be challenged and removed .
</item 11>

<item 12>
Dancing with the Stars (U.S. season 1)
Unsourced material may be challenged and removed . ( August 2015 ) ( Learn how and when to remove this template message ) The six professionals and celebrities
that competed were : Celebrity Notability ( known for ) Professional partner Status Trista Sutter Reality television star Louis Van Amstel Eliminated 1st on
June 8 , 2005 Evander Holyfield Professional boxer Edyta Sliwinska Eliminated 2nd on June 15 , 2005 Rachel Hunter Supermodel & actress Jonathan Roberts
Eliminated 3rd on June 22 , 2005 Joey McIntyre New Kids on the Block singer Ashly DelGrosso Third place on June 29 , 2005 John O'Hurley Actor & game show host
Charlotte Jorgensen Runner - up on July 6 , 2005 Kelly Monaco Actress Alec Mazo Winner on July 6 , 2005 † Kelly Monaco returned for the All - Stars season ,
where this time she was paired with Valentin Chmerkovskiy . They finished third .
</item 12>

<item 13>
Dancing with the Stars (U.S. season 1)
Jump up ^ Maynard , John ( 2005 - 07 - 13 ) . `` ABC Cuts In : ' Dancing ' Racks Up No. 1 Summer Ratings '' . The Washington Post . Retrieved 2009 - 05 - 06 .
Jump up ^ https://web.archive.org/web/20050521021850/http://abc.go.com/primetime/dancing/bios/cast.html Jump up ^ `` Dancing with the Stars : Episode 101 '' .
TV.com . Retrieved 2009 - 05 - 06 . Jump up ^ `` Dancing with the Stars : Episode 102 '' . TV.com . Retrieved 2009 - 05 - 06 . Jump up ^ `` Dancing with the
Stars : Episode 103 '' . TV.com . Retrieved 2009 - 05 - 06 . Jump up ^ `` Dancing with the Stars : Episode 104 '' . TV.com . Retrieved 2009 - 05 - 06 . Jump up
^ `` Dancing with the Stars : Episode 105 '' . TV.com .
</item 13>

<item 14>
Dancing with the Stars (U.S. season 1)
Martinez Donald Driver Melissa Rycroft Kellie Pickler Amber Riley Meryl Davis Alfonso Ribeiro Rumer Willis Bindi Irwin Nyle DiMarco Laurie Hernandez Rashad
Jennings Jordan Fisher Professional Alec Mazo Cheryl Burke Julianne Hough Mark Ballas Derek Hough Kym Johnson Karina Smirnoff Peta Murgatroyd Tony Dovolani
Maksim Chmerkovskiy Witney Carson Valentin Chmerkovskiy Emma Slater Lindsay Arnold Spin - off Dancing with the Stars Junior Games Dancing with the Stars We
Dance ! Retrieved from `` https://en.wikipedia.org/w/index.php?title=Dancing_with_the_Stars_(U.S._season_1)&oldid=809378398 '' Categories : Dancing with the
Stars ( U.S. TV series ) 2005 American television seasons Hidden categories : Television season articles that use custom fields Infobox television season
articles that use the season name parameter Articles needing additional references from August 2015 All articles needing additional references Talk Contents
About Wikipedia Español Français Edit links This page was last edited on 8 November 2017 , at 18 : 55 .
</item 14>

<item 15>
Dancing with the Stars (U.S. season 1)
Jump up ^ `` Dancing with the Stars : Episode 105 '' . TV.com . Retrieved 2009 - 05 - 06 . Jump up ^ `` Dancing with the Stars : Episode 106 '' . TV.com .
Retrieved 2009 - 05 - 06 . External links ( edit ) Official website ( hide ) Dancing with the Stars ( U.S. TV series ) Seasons 5 6 7 8 9 10 11 12 13 14 15 16 17
18 19 20 21 22 23 24 25 Participants List of competitors Winners Celebrity Kelly Monaco Drew Lachey Emmitt Smith Apolo Anton Ohno Hélio Castroneves Kristi
Yamaguchi Brooke Burke Shawn Johnson Donny Osmond Nicole Scherzinger Jennifer Grey Hines Ward J.R.
</item 15>

<item 16>
Dancing with the Stars (U.S. season 1)
8 , 7 ) Tango `` Dance with Me '' -- Debelah Morgan Safe Joey & Ashly 22 ( 7 , 7 , 8 ) Jive `` I 'm Still Standing '' -- Elton John Bottom two Week 4 ( edit )
Running order Couple Score Dance Music Result Joey & Ashly 20 ( 7 , 6 , 7 ) Samba `` Tequila '' -- The Champs Safe Rachel & Jonathan 25 ( 7 , 9 , 9 ) Samba ``
Soul Bossa Nova '' -- Quincy Jones Eliminated John & Charlotte 21 ( 7 , 8 , 6 ) Samba `` Just The Two of Us '' -- Grover Washington , Jr. and Bill Withers
Bottom two Kelly & Alec 26 ( 9 , 9 , 8 ) Samba `` Bailamos '' -- Enrique Iglesias Safe John & Charlotte Rachel & Jonathan Kelly & Alec Joey & Ashly N / A
Viennese Waltz `` I Got You Babe '' -- Sonny & Cher Week 5 ( edit ) Running order Couple Score Dance Music Result John & Charlotte 27 ( 9 , 9 ,
</item 16>

<item 17>
Dancing with the Stars (U.S. season 1)
6 , 7 ) Waltz `` Three Times A Lady '' -- Lionel Richie Evander & Edyta 18 ( 5 , 7 , 6 ) Cha - cha - cha `` Respect '' -- Aretha Franklin Kelly & Alec 13 ( 5 ,
4 , 4 ) Waltz `` I Have Nothing '' -- Whitney Houston John & Charlotte 20 ( 7 , 7 , 6 ) Cha - cha - cha `` September '' -- Earth , Wind & Fire Trista & Louis 18
( 6 , 6 , 6 ) Waltz `` Come Away with Me '' -- Norah Jones Week 2 ( edit ) Running order Couple Score Dance Music Result Rachel & Jonathan 24 ( 8 , 8 , 8 )
Rumba `` I Do n't Wanna Miss a Thing '' -- Aerosmith from Armageddon Bottom two Joey & Ashly 21 ( 8 , 7 , 6 ) Quickstep `` You 're The One That I Want '' --
John Travolta and Olivia Newton - John Safe Trista & Louis 19 ( 6 , 7 ,
</item 17>

<item 18>
Dancing with the Stars (U.S. season 1)
9 , 9 ) Foxtrot `` Let There Be Love '' -- Nat King Cole Safe 27 ( 9 , 9 , 9 ) Paso doble `` España cañí '' -- Mexicana Aleque la - Band Kelly & Alec 22 ( 8 , 7
, 7 ) Foxtrot `` Do n't Know Why '' -- Norah Jones Bottom two 25 ( 9 , 8 , 8 ) Paso doble `` Bamboleo '' -- Gipsy Kings Joey & Ashly 20 ( 8 , 6 , 6 ) Foxtrot ``
Big Spender '' -- Shirley Bassey from Sweet Charity Third place 25 ( 9 , 8 , 8 ) Paso doble `` Eye of the Tiger '' -- Survivor Week 6 : Finale ( edit ) Running
order Couple Score Dance Music Result John & Charlotte 27 ( 9 , 9 , 9 ) Quickstep `` Let 's Face The Music and Dance '' -- Irving Berlin Runner - up 27 ( 9 , 9
,
</item 18>

<item 19>
Dancing with the Stars (U.S. season 1)
7 , 6 ) Rumba `` Endless Love '' -- Diana Ross and Lionel Richie Eliminated John & Charlotte 26 ( 8 , 9 , 9 ) Quickstep `` Let 's Face The Music and Dance '' --
Irving Berlin Safe Kelly & Alec 17 ( 5 , 6 , 6 ) Rumba `` Hero '' -- Enrique Iglesias Safe Evander & Edyta 14 ( 5 , 4 , 5 ) Quickstep `` It Do n't Mean a Thing
'' -- Duke Ellington Safe Week 3 ( edit ) Running order Couple Score Dance Music Result Evander & Edyta 13 ( 5 , 4 , 4 ) Jive `` Reet Petite '' -- Jackie Wilson
Eliminated Rachel & Jonathan 26 ( 8 , 9 , 9 ) Tango `` Toxic '' -- Britney Spears Safe Kelly & Alec 21 ( 6 , 7 , 8 ) Jive `` Footloose '' -- Kenny Loggins Safe
John & Charlotte 24 ( 9 , 8 ,
</item 19>

<item 20>
Dancing with the Stars (U.S. season 1)
9 , 9 ) Freestyle `` I 'm So Excited '' -- The Pointer Sisters Kelly & Alec 25 ( 7 , 9 , 9 ) Samba `` Bailamos '' -- Enrique Iglesias Winner 30 ( 10 , 10 , 10 )
Freestyle `` Let 's Get Loud '' -- Jennifer Lopez Dance off ( edit ) Running order Couple Score Style Music Result Kelly & Alec 25 ( 7 , 9 , 9 ) Cha - cha - cha
`` Lady Marmalade '' -- All Saints Runner - up 24 ( 9 , 7 , 8 ) Quickstep `` Diamonds are a Girl 's Best Friend '' -- Marilyn Monroe 25 ( 8 , 8 , 9 ) Freestyle
`` Get The Party Started '' -- Pink John & Charlotte 22 ( 7 , 8 , 7 ) Rumba `` The Look of Love '' -- Anita Baker Winner 30 ( 10 , 10 , 10 ) Waltz `` You Light
Up My Life '' -- Whitney Houston 25 ( 8 , 8 ,
</item 20>
=== END ITEM id=5daaef396d60510b ===

=== ITEM id=db624fe563516bc7 ===
Gold sentences and facts:
Sentence 0: Compared to the acetabulum ( at the hip - joint ) the glenoid cavity is relatively shallow . This makes the shoulder joint prone to dislocation ( luxation ) . Strong glenohumeral ligaments and muscles prevents dislocation in most cases .
  Fact 0.0: The glenoid cavity is relatively shallow compared to the acetabulum, which is at the hip joint.
  Fact 0.1: The shallow glenoid cavity makes the shoulder joint prone to dislocation (luxation).
  Fact 0.2: Strong glenohumeral ligaments and muscles prevent dislocation in most cases.

Retrieved items:
<item 1>
Middle cranial fossa
It is traversed by the squamosal , sphenoparietal , sphenosquamosal , and sphenopetrosal sutures . It houses the temporal lobes of the brain and the pituitary
gland . A middle fossa craniotomy is one means to surgically remove acoustic neuromas ( vestibular schwannoma ) growing within the internal auditory canal of
the temporal bone . Middle cranial fossa surgical anatomy as demonstrated in a right cadaver temporal bone by Dr Jack M Kartush - view from above . Contents (
hide ) 1 Middle part 2 Lateral parts 3 See also 4 References 5 Additional images 6 External links Middle part ( edit ) The middle part of the fossa presents ,
in front , the chiasmatic groove and tuberculum sellae ; the chiasmatic groove ends on either side at the optic foramen , which transmits the optic nerve and
ophthalmic artery to the orbital cavity . Behind the optic foramen the anterior clinoid process is directed backward and medialward and gives attachment to the
tentorium cerebelli .
</item 1>

<item 2>
Glenoid cavity
edu Anatomy figure : 03 : 02 - 07 at Human Anatomy Online , SUNY Downstate Medical Center Mechanics of Glenohumeral Instability at University of Washington
Department of Orthopaedics ( hide ) Bones of the arm Shoulder girdle , clavicle conoid tubercle trapezoid line costal tuberosity subclavian groove Scapula
fossae ( subscapular , supraspinatous , infraspinatous ) notches ( suprascapular , great scapular ) glenoid cavity tubercles ( infraglenoid , supraglenoid )
spine of scapula acromion coracoid process angles ( superior , inferior , lateral ) Humerus upper extremity : necks ( anatomical , surgical ) tubercles (
greater , lesser ) bicipital groove body : radial sulcus deltoid tuberosity lower extremity : capitulum trochlea epicondyles ( lateral , medial ) supracondylar
ridges ( lateral , medial ) fossae ( radial , coronoid , olecranon ) Forearm Radius near elbow ( head , tuberosity ) near wrist ( ulnar notch , styloid process
,
</item 2>

<item 3>
Middle cranial fossa
On the anterior surface of the petrous portion of the temporal bone are seen the eminence caused by the projection of the superior semicircular canal ; in front
of and a little lateral to this a depression corresponding to the roof of the tympanic cavity ; the groove leading to the hiatus of the facial canal , for the
transmission of the greater superficial petrosal nerve and the petrosal branch of the middle meningeal artery ; beneath it , the smaller groove , for the
passage of the lesser superficial petrosal nerve ; and , near the apex of the bone , the depression for the semilunar ganglion and the orifice of the carotid
canal . See also ( edit ) Anterior cranial fossa Posterior cranial fossa References ( edit ) This article incorporates text in the public domain from the 20th
edition of Gray 's Anatomy ( 1918 ) Jump up ^ Mancall , Elliott L. ; Brock , David G. , eds. ( 2011 ) . `` Cranial Fossae '' . Gray 's Clinical Anatomy .
Elsevier Health Sciences . p. 154 . ISBN 9781437735802 .
</item 3>

<item 4>
Middle cranial fossa
Lateral parts ( edit ) The lateral parts of the middle fossa are of considerable depth , and support the temporal lobes of the brain . They are marked by
depressions for the brain convolutions and traversed by furrows for the anterior and posterior branches of the middle meningeal vessels . These furrows begin
near the foramen spinosum , and the anterior runs forward and upward to the sphenoidal angle of the parietal , where it is sometimes converted into a bony canal
; the posterior runs lateralward and backward across the temporal squama and passes on to the parietal near the middle of its lower border . The following
apertures are also to be seen . In front is the superior orbital fissure , bounded above by the small wing , below , by the great wing , and medially , by the
body of the sphenoid ; it is usually completed laterally by the orbital plate of the frontal bone .
</item 4>

<item 5>
Serratus anterior muscle
In primitive life forms , the main function of the axioscapular group is to control the movements of the vertebral border of the scapula : fibers concerned with
the dorsal movement of scapula evolved into the rhomboids , those with ventral motion into serratus anterior , and those with cranial movements into levator
scapulae . The evolution of the serratus anterior itself has resulted in ( 1 ) grouping of its distal and proximal fibers , ( 2 ) size reduction of its
intermediate fibers , and ( 3 ) the insertion of its dominant superior and inferior parts onto the superior and inferior angles of the scapula . In primates ,
the thoracic cage is wide and the scapula is rotated onto its posterior side to have the glenoid cavity face laterally . Additionally , the clavicle takes care
of medial forces . In cursorial mammals ( for example the horse and other quadrupeds ) , the scapula is hanging vertically on the side of the thorax and the
clavicle is absent .
</item 5>

<item 6>
Glenoid cavity
Strong glenohumeral ligaments and muscles prevents dislocation in most cases . By being so shallow the glenoid cavity allows the shoulder joint to have the
greatest mobility of all joints in the body , allowing 120 degrees of unassisted flexion . Additional range of motion in shoulder flexion ( typically up to 180
degrees in humans ) is also accomplished by the great mobility of the scapula ( shoulder blade ) through a process known as scapulohumeral rhythm . Contents (
hide ) 1 Evolution 1.1 In dinosaurs 2 Additional images 3 See also 4 Notes 5 References 6 References 7 External links Evolution ( edit ) Interpretations of the
fossil remains of Australopithecus africanas ( STS 7 ) and A. afarensis ( AL 288 - 1 ; a.k.a. Lucy ) suggest that the glenoid fossa was oriented more cranially
in these species than in modern humans .
</item 6>

<item 7>
Serratus anterior muscle
144 Jump up ^ Giuseppe Milano ; Andrea Grasso ( 16 December 2013 ) . Shoulder Arthroscopy : Principles and Practice . Springer Science & Business Media . pp.
549 -- . ISBN 978 - 1 - 4471 - 5427 - 3 . Jump up ^ Giuseppe Milano ; Andrea Grasso ( 16 December 2013 ) . Shoulder Arthroscopy : Principles and Practice .
Springer Science & Business Media . pp. 551 -- . ISBN 978 - 1 - 4471 - 5427 - 3 . Jump up ^ For Strong Healthy Shoulders , Functional Anatomy Surrounding the
Scapulae by Bill Hartman and Mike Robertson . ^ Jump up to : Brand 2008 , pp. 540 -- 41 Jump up ^ Preuschoft 2004 , pp. 369 -- 72 References ( edit ) Brand ,
R.A. ( 2008 ) . `` Origin and Comparative Anatomy of the Pectoral Limb '' . Clinical Orthopaedics and Related Research . 466 ( 3 ) : 531 -- 42 .
</item 7>

<item 8>
Human digestive system
Pancreas Frey 's procedure Pancreas transplantation Pancreatectomy Pancreaticoduodenectomy Puestow procedure Abdominopelvic Peritoneum Diagnostic peritoneal
lavage Intraperitoneal injection Laparoscopy Omentopexy Paracentesis Peritoneal dialysis Hernia Hernia repair : Inguinal hernia surgery Femoral hernia repair
Other Laparotomy Exploratory laparotomy Rapid urease test / Urea breath test CPRs MELD PELD UKELD Child -- Pugh score Ranson criteria Milan criteria Human
systems and organs Musculoskeletal Skeletal system Bone Carpus Collar bone ( clavicle ) Thigh bone ( femur ) Fibula Humerus Mandible Metacarpus Metatarsus
Ossicles Patella Phalanges Radius Skull Tarsus Tibia Ulna Rib Vertebra Pelvis Sternum Cartilage Joints Fibrous joint Cartilaginous joint Synovial joint Muscular
system Muscle Tendon Diaphragm Circulatory system Cardiovascular system peripheral Artery Vein Lymphatic vessel Heart Lymphatic system primary Bone marrow
Thymus secondary Spleen Lymph node CNS equivalent Glymphatic system
</item 8>

<item 9>
Gallbladder
( hide ) Anatomy of the liver , pancreas and biliary tree Liver Bare area Cantlie line Ligamentum venosum Porta hepatis Round ligament Lobes of liver Caudate
Quadrate Fibrous capsule of Glisson Perisinusoidal space Liver sinusoid Periportal space Portal triad Lobules of liver Liver segment Microanatomy Hepatocyte
Hepatic stellate cell Kupffer cell Biliary tract Bile ducts Intrahepatic bile ducts Bile canaliculus Canals of Hering Interlobular Left hepatic duct Right
hepatic duct Common hepatic duct Gallbladder Cystic duct Common bile duct Ampulla of Vater Sphincter of Oddi Cells Cholecystocyte Pancreas Gross Tail Body Neck
Head ( Uncinate process ) Ducts main accessory Microanatomy Pancreatic islets Centroacinar cell Stellate cell GND : 4071544 - 9 NDL : 00572670 Retrieved from ``
https://en.wikipedia.org/w/index.
</item 9>

<item 10>
Glenoid cavity
Animation of glenohumeral joint . The muscle shown is supraspinatus muscle . See also ( edit ) Glenopolar angle Notes ( edit ) Jump up ^ The word glenoid is
pronounced / ˈɡliːnɔɪd / or / ˈɡlɛnɔɪd / ( both are common ) and is from Greek : gléne , `` socket '' , reflecting the shoulder joint 's ball - and - socket
form . References ( edit ) Jump up ^ `` Scapulohumeral Rhythm - Physiopedia , universal access to physiotherapy knowledge '' . www.physio-pedia.com . Retrieved
2016 - 09 - 01 . Jump up ^ Larson 2009 , p. 65 Jump up ^ Martin , A.J. ( 2006 ) . Introduction to the Study of Dinosaurs . Second Edition . Oxford , Blackwell
Publishing . pg. 299 - 300 . ISBN 1 - 4051 - 3413 - 5 .
</item 10>

<item 11>
Glenoid cavity
This reflects the importance of overhead limb postures and suggests a retention of arboreal adaptations in these hominoid primates , whereas the lateral
orientation of the glenoid in modern humans reflects the typical lowered position of the arm . In dinosaurs ( edit ) In dinosaurs the main bones of the pectoral
girdle were the scapula ( shoulder blade ) and the coracoid , both of which directly articulated with the clavicle . The place on the scapula where it
articulated with the humerus ( upper bone of the forelimb ) is called the glenoid . The glenoid is important because it defines the range of motion of the
humerus . Additional images ( edit ) Left scapula . Glenoid cavity shown in red . Animation . Glenoid cavity shown in red . Glenoid fossa of right side .
Anterior view of left scapula showing glenoid cavity `` 2 '' Animation of shoulder joint . The muscles shown are subscapularis muscle ( at right ) ,
infraspinatus muscle ( at top left ) , teres minor muscle ( at bottom left ) .
</item 11>

<item 12>
Glenoid cavity
tuberosity ) near wrist ( ulnar notch , styloid process , Lister 's tubercle ) Ulna near elbow ( tuberosity , olecranon , coronoid process , radial notch ,
trochlear notch ) near wrist ( styloid process ) Hand Carpal bones scaphoid lunate triquetral pisiform trapezium trapezoid capitate hamate hamulus Metacarpal
bones 1st 2nd 3rd 4th 5th Phalanges proximal intermediate distal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Glenoid_cavity&oldid=805938319 ''
Categories : Wikipedia articles incorporating text from the 20th edition of Gray 's Anatomy ( 1918 ) Shoulder Scapula Hidden categories : Articles containing
Greek - language text Medicine infobox template using GraySubject or GrayPage Medicine infobox template using Dorlands parameter Talk Contents About Wikipedia
Deutsch Español فارسی Français Galego Ido Italiano Magyar Português Svenska ไทย Українська Edit links This page was last edited on 18 October 2017 ,
</item 12>

<item 13>
Middle cranial fossa
It transmits to the orbital cavity the oculomotor , the trochlear , the ophthalmic division of the trigeminal , and the abducent nerves , some filaments from
the cavernous plexus of the sympathetic , and the orbital branch of the middle meningeal artery ; and from the orbital cavity a recurrent branch from the
lacrimal artery to the dura mater , and the ophthalmic veins . Behind the medial end of the superior orbital fissure is the foramen rotundum , for the passage
of the maxillary nerve . Behind and lateral to the foramen rotundum is the foramen ovale , which transmits the mandibular nerve , the accessory meningeal artery
, and the lesser superficial petrosal nerve . Medial to the foramen ovale is the foramen Vesalii , which varies in size in different individuals , and is often
absent ; when present , it opens below at the lateral side of the scaphoid fossa , and transmits a small vein .
</item 13>

<item 14>
Glenoid cavity
at 16 : 19 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 14>

<item 15>
Glenoid cavity
This type of joint is classified as a synovial , ball and socket joint . The humerus is held in place within the glenoid cavity by means of the long head of the
biceps tendon . This tendon originates on the superior margin of the glenoid cavity and loops over the shoulder , bracing humerus against the cavity . The
rotator cuff also reinforces this joint more specifically with the supraspinatus tendon to hold the head of the humerus in the glenoid cavity . The cavity
surface is covered with cartilage in the fresh state ; and its margins , slightly raised , give attachment to a fibrocartilaginous structure , the glenoid
labrum , which deepens the cavity . This cartilage is very susceptible to tearing . When torn , it is most commonly known as a SLAP lesion which is generally
caused by repetitive shoulder movements . Compared to the acetabulum ( at the hip - joint ) the glenoid cavity is relatively shallow . This makes the shoulder
joint prone to dislocation ( luxation ) . Strong glenohumeral ligaments and muscles prevents dislocation in most cases .
</item 15>

<item 16>
Glenoid cavity
ISBN 1 - 4051 - 3413 - 5 . This article incorporates text in the public domain from the 20th edition of Gray 's Anatomy ( 1918 ) References ( edit ) Larson ,
Susan G. ( 2009 ) . `` Evolution of the Hominin Shoulder : Early Homo '' . In Grine , Frederick E. ; Fleagle , John G. ; Leakey , Richard E. The First Humans --
Origin and Early Evolution of the Genus Homo . Springer . doi : 10.1007 / 978 - 1 - 4020 - 9980 - 9 . ISBN 978 - 1 - 4020 - 9979 - 3 . ANATOMY & PHYSIOLOGY :
THE UNITY OF FORM AND FUNCTION , SIXTH EDITION Published by McGraw - Hill Written by Kenneth Saladin
http://www.ucsfhealth.org/conditions/glenoid_labrum_tear/index.html External links ( edit ) Wikimedia Commons has media related to Glenoid cavity . Diagram at
cerrocoso.edu Anatomy figure : 03 : 02 - 07 at Human Anatomy Online ,
</item 16>

<item 17>
Middle cranial fossa
Behind the tuberculum sellæ is a deep depression , the sella turcica , containing the fossa hypophyseos , which lodges the hypophysis , and presents on its
anterior wall the middle clinoid processes . The sella turcica is bounded posteriorly by a quadrilateral plate of bone , the dorsum sellae , the upper angles of
which are surmounted by the posterior clinoid processes : these afford attachment to the tentorium cerebelli , and below each is a notch for the abducent nerve
. On either side of the sella turcica is the carotid groove , which is broad , shallow , and curved somewhat like the italic letter f . It begins behind at the
foramen lacerum , and ends on the medial side of the anterior clinoid process , where it is sometimes converted into a foramen ( carotico - clinoid ) by the
union of the anterior with the middle clinoid process ; posteriorly , it is bounded laterally by the lingula . This groove lodges the cavernous sinus and the
internal carotid artery , the latter being surrounded by a plexus of sympathetic nerves .
</item 17>

<item 18>
Glenoid cavity
Glenoid cavity - wikipedia Glenoid cavity Jump to : navigation , search Glenoid cavity Costal surface of left scapula . Glenoid cavity shown in red . Glenoid
cavity shown in red . This cavity articulates with the head of the humerus . Details Identifiers Latin cavitas glenoidalis , fossa glenoidalis Dorlands /
Elsevier c_16 / 12220465 TA A02. 4.01. 019 FMA 23275 Anatomical terms of bone ( edit on Wikidata ) The glenoid cavity or glenoid fossa of scapula is a part of
the shoulder . It is a shallow , pyriform articular surface , which is located on the lateral angle of the scapula . It is directed laterally and forward and
articulates with the head of the humerus ; it is broader below than above and its vertical diameter is the longest . This cavity forms the glenohumeral joint
along with the humerus . This type of joint is classified as a synovial , ball and socket joint .
</item 18>

<item 19>
Middle cranial fossa
p. 154 . ISBN 9781437735802 . Additional images ( edit ) Middle cranial fossa at human foetus Base of skull Middle cranial fossa Middle cranial fossa Middle
cranial fossa External links ( edit ) Wikimedia Commons has media related to Middle cranial fossa . Anatomy photo : 22 : os - 0802 at the SUNY Downstate Medical
Center Compound structures of skull Neurocranium Calvaria Diploë Asterion Pterion Stephanion Inion Bregma Lambda Fossae anterior middle posterior cranial cavity
Base of skull Fontanelle anterior posterior sphenoidal mastoid Facial skeleton Nasion Gonion Both dacryon zygomatic arch temporal fossa infratemporal fossa
pterygomaxillary fissure pterygopalatine fossa Foramina of the skull ( and canals , fissures , meatus , and hiatus ) Anterior cranial fossa to Orbit : ethmoidal
foramina anterior posterior to Nasal cavity : olfactory foramina ( CN - I ) foramen cecum Middle cranial fossa to Orbit : optic canal ( CN - II ) superior
orbital fissure ( CN - III ,
</item 19>

<item 20>
Ossification center
Here and there the matrix between two cells of the same row also becomes calcified , and transverse bars of calcified substance stretch across from one
calcareous column to another . Thus there are longitudinal groups of the cartilage cells enclosed in oblong cavities , the walls of which are formed of
calcified matrix which cuts off all nutrition from the cells ; the cells , in consequence , atrophy , leaving spaces called the primary areolæ . Types of
ossification centers ( edit ) Section of fetal bone of cat . ir . Irruption of the subperiosteal tissue . p . Fibrous layer of the periosteum . o . Layer of
osteoblasts . im . Subperiosteal bony deposit . There are two types of ossification centers -- primary and secondary . A primary ossification center is the
first area of a bone to start ossifying . It usually appears during prenatal development in the central part of each developing bone . In long bones the primary
centers occur in the diaphysis / shaft and in irregular bones the primary centers occur usually in the body of the bone .
</item 20>
=== END ITEM id=db624fe563516bc7 ===
