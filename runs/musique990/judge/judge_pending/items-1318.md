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

This file has 3 items.

=== ITEM id=fa9e14d2efe3f607 ===
Gold sentences and facts:
Sentence 0: Sir John Everett Millais, 1st Baronet ( , ; 8 June 1829 – 13 August 1896) was an English painter and illustrator who was one of the founders of the Pre-Raphaelite Brotherhood. He was a child prodigy who, aged eleven, became the youngest student to enter the Royal Academy Schools. The Pre-Raphaelite Brotherhood was founded at his family home in London, at 83 Gower Street (now number 7). Millais became the most famous exponent of the style, his painting "Christ in the House of His Parents" (1850) generating considerable controversy, and painting perhaps the embodiment of the school, "Ophelia", in 1850-51.
  Fact 0.0: Sir John Everett Millais, 1st Baronet, was born on 8 June 1829 and died on 13 August 1896.
  Fact 0.1: Millais was an English painter and illustrator.
  Fact 0.2: Millais was one of the founders of the Pre-Raphaelite Brotherhood.
  Fact 0.3: Millais was a child prodigy.
  Fact 0.4: Millais, aged eleven, became the youngest student to enter the Royal Academy Schools.
  Fact 0.5: The Pre-Raphaelite Brotherhood was founded at Millais's family home in London.
  Fact 0.6: Millais's family home was at 83 Gower Street (now number 7).
  Fact 0.7: Millais became the most famous exponent of the Pre-Raphaelite style.
  Fact 0.8: Millais's painting 'Christ in the House of His Parents' (1850) generated considerable controversy.
  Fact 0.9: Millais painted 'Ophelia' in 1850-51.
  Fact 0.10: 'Ophelia' is perhaps the embodiment of the Pre-Raphaelite school.
Sentence 1: Autumn Leaves (1856) is a painting by John Everett Millais exhibited at the Royal Academy in 1856. It was described by the critic John Ruskin as "the first instance of a perfectly painted twilight." Millais' wife Effie wrote that he had intended to create a picture that was "full of beauty and without a subject".
  Fact 1.0: Autumn Leaves (1856) is a painting by John Everett Millais.
  Fact 1.1: Autumn Leaves was exhibited at the Royal Academy in 1856.
  Fact 1.2: The critic John Ruskin described Autumn Leaves as 'the first instance of a perfectly painted twilight.'
  Fact 1.3: Millais's wife Effie wrote that he had intended to create a picture that was 'full of beauty and without a subject.'

Retrieved items:
<item 1>
William Alfred
William Alfred (August 16, 1922 – May 20, 1999) was a playwright and Professor of English literature at Harvard University. He was born in Brooklyn, New York,
and served in the Army tank corps and quartermaster's corps in World War II. He received a B.A. from Brooklyn College in 1948, and received an M.A. in English
from Harvard in 1949. He earned his Ph.D. at Harvard in 1954. He began teaching at Harvard that same year and was appointed full professor in 1963, and in 1980
named Abbott Lawrence Lowell Professor of the Humanities. He retired in 1991.
</item 1>

<item 2>
Let the Jukebox Keep On Playing
"Let the Jukebox Keep On Playing" is a 1955 country song written by Carl Perkins. It was released on October 22, 1955 by Sun Records as a 78 and 45 single, 224,
b/w "Gone, Gone, Gone". The song was a follow-up to "Turn Around", released on Flip.
</item 2>

<item 3>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 3>

<item 4>
Lyle R. Wheeler
Lyle Reynolds Wheeler (February 2, 1905 – January 10, 1990) was an American motion picture art director. He received five Academy Awards — for "Gone with the
Wind" (1939), "Anna and the King of Siam" (1946), "The Robe" (1953), "The King and I" (1956) and "The Diary of Anne Frank" (1959).
</item 4>

<item 5>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 5>

<item 6>
Don Hassler
Don Hassler (June 6, 1929 – August 20, 2013) was an American composer, musician, and A&R representative. He is known for his membership and performances in jazz
bands and symphonic orchestras, in which he played the saxophone and bassoon. He also served in military bands for seventeen years, including as the commander
of the 63rd Infantry Division Band.
</item 6>

<item 7>
Bob Ross
Robert Norman Ross (October 29, 1942 -- July 4, 1995) was an American painter, art instructor, and television host. He was the creator and host of The Joy of
Painting, an instructional television program that aired from 1983 to 1994 on PBS in the United States, and also aired in Canada, Latin America, and Europe.
Ross went from being a public television personality in the 1980s and 1990s to being an Internet celebrity in the 21st century, becoming popular with fans on
YouTube and many other websites after his death.
</item 7>

<item 8>
Adolf Fredrik Lindblad
Adolf Fredrik Lindblad (1 February 1801, Skänninge – 23 August 1878, Linköping) was a Swedish composer from the Romantic era. He is mostly known for his
compositions of Swedish song or "lieder", of which he produced over 200. His other well-known compositions include his "Symphony No. 1 in C major", "Symphony
No. 2 in D major", and an opera titled "Frondörerna" ("The Rebels"). He was a well-respected friend of Felix Mendelssohn, and had a collaborative relationship
with the famous Swedish soprano, Jenny Lind.
</item 8>

<item 9>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is known for playing the role of Adam Kendall
on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 9>

<item 10>
21 Days
With Vivien Leigh's star turn due to her performance as Scarlett O'Hara in "Gone with the Wind" (1939), Korda shelved "21 Days" for two years before releasing
it to Columbia Pictures. Bosley Crowther in his review for "The New York Times", said, "True, it is no deathless drama—is little more than a cultivated
penny-thriller, in fact—and Miss Leigh, as the party of the second part, is required to devote her charm and talents to nothing more constructive than making
the apparently inevitable parting from poor Mr. Olivier seem exceedingly painful, indeed. But it is a highly charged "meller," rigid throughout with suspense
and nicely laced with much tender emotion."
</item 10>

<item 11>
Justin Tuveri
Justin Tuveri (May 13, 1898 – October 5, 2007) was, at age 109, one of the last Italian veterans of the First World War and a French citizen at the time of his
death.
</item 11>

<item 12>
Hazel Miner
After her death, she became a national American heroine. Her actions were celebrated in a folk ballad and were published in many newspaper and magazine articles
in the subsequent decades.
</item 12>

<item 13>
Louis van Waefelghem
Louis van Waefelghem (13 January 1840 in Bruges – 19 June 1908 in Paris) was a Belgian violinist, violist and one of the greatest viola d'amore players of the
19th century. He also composed several works and made transcriptions for viola and viola d'amore.
</item 13>

<item 14>
Live at Memory Lane
Live at Memory Lane is a live album by jazz cornetist Nat Adderley released on the Atlantic label featuring performances by Adderley's Quintet with Joe
Henderson, Joe Zawinul, Victor Gaskin, and Roy McCurdy.
</item 14>

<item 15>
Armando Zeferino Soares
Armando Zeferino Soares, (1920 in São Nicolau, Cape Verde - April 3, 2007) was a Capeverdean composer, author of the famous song "Sodade".
</item 15>

<item 16>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 16>

<item 17>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 17>

<item 18>
That's All Right
Elvis Presley's version was recorded in July 1954. Its catalogue number was Sun 209. The label reads ``That's All Right ''(omitting`` Mama'' from the original
title), and names the performers as Elvis Presley, Scotty and Bill. Arthur Crudup was credited as the composer on the label of Presley's single, but even after
legal battles into the 1970s, was reportedly never paid royalties. An out - of - court settlement was supposed to pay Crudup an estimated $60,000 in back
royalties, but never materialized. Crudup had used lines in his song that had been present in earlier blues recordings, including Blind Lemon Jefferson's 1926
song ``That Black Snake Moan ''.
</item 18>

<item 19>
Oldest people
Rank Name Sex Birth date Death date Age Place of death or residence Jeanne Calment 21 February 1875 4 August 1997 122 years, 164 days France Sarah Knauss 24
September 1880 30 December 1999 119 years, 97 days United States Lucy Hannah 16 July 1875 21 March 1993 117 years, 248 days United States Marie - Louise
Meilleur 29 August 1880 16 April 1998 117 years, 230 days Canada 5 Violet Brown 10 March 1900 15 September 2017 117 years, 189 days Jamaica 6 Emma Morano 29
November 1899 15 April 2017 117 years, 137 days Italy 7 Nabi Tajima 4 August 1900 Living 7004428270000000000 ♠ 117 years, 93 days Japan 8 Misao Okawa 5 March
1898 1 April 2015 117 years, 27 days Japan 9 María Capovilla 14 September 1889 27 August 2006 116 years,
</item 19>

<item 20>
Amy McKenzie
Amy McKenzie (born August 2, 1959 in Appleton, Wisconsin) is an American producer, director, and actress. She is one of the founders of the New Age Vaudeville
theatre company and the Third Avenue Playhouse.
</item 20>

<item 21>
Charles Lamy
Charles Lamy (28 August 1857 – 15 June 1940) was a French actor. He was often cast to play aristocratic characters.
</item 21>

<item 22>
Ann Hampton Callaway
Ann Hampton Callaway (born May 30, 1958) is a jazz singer, songwriter, and actress. She wrote and sang the theme song for the TV series The Nanny.
</item 22>

<item 23>
Eugene Paul Nassar
Eugene Paul Nassar (20 June 1935 - 7 April 2017), was Professor of English Emeritus of Utica College, Utica, New York, the author of several books of literary
criticism in the close analysis tradition of his teachers, John Crowe Ransom at Kenyon College, Christopher Ricks at Oxford University, Arthur Mizener of
Cornell University, and his critical model and mentor, Cleanth Brooks. He wrote long studies of the figural images in Wallace Stevens, the lyric passages in The
Cantos of Ezra Pound, and of Hart Crane’s The Bridge, along with numerous essays in criticism of poems, drama and fiction. He also edited an anthology of the
illustrations to Dante’s “Inferno,” various essays in sociological criticism, essays and reviews in many journals, and several books. He held the Rhodes
Scholarship and a Fellowship from the National Endowment for the Humanities. Professor Nassar wrote a memoir of growing up in a Lebanese Christian family in the
Italian-American neighborhood of East Utica, NY, entitled "Wind of the Land". Dr. Nassar was founder and former Director of the Ethnic Heritage Studies Center
at Utica College.
</item 23>

<item 24>
Harry Davenport (actor)
Harold George Bryant Davenport (January 19, 1866 -- August 9, 1949) was an American film and stage actor who worked in show business from the age of six until
his death. After a long and prolific Broadway career, he came to Hollywood in the 1930s and appeared in films, including Gone with the Wind (1939), in which he
played Dr. Meade.
</item 24>

<item 25>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 25>

<item 26>
Vivien Leigh
Vivien Leigh (born Vivian Mary Hartley, and also known as Lady Olivier after 1947; 5 November 1913 -- 8 July 1967) was an English stage and film actress. She
won two Academy Awards for Best Actress for her iconic performances as Scarlett O'Hara in Gone with the Wind (1939) and Blanche DuBois in the film version of A
Streetcar Named Desire (1951), a role she had also played on stage in London's West End in 1949. She also won a Tony Award for her work in the Broadway musical
version of Tovarich (1963).
</item 26>

<item 27>
Vestal Goodman
Vestal Goodman died at the age 74 of complications from influenza while on Christmas vacation in Florida with her family. She died in the ambulance on the way
to the hospital in Celebration, Florida. Her son Rick said it was very appropriate for her death that it would happen in a place called Celebration.
</item 27>

<item 28>
Arto Monaco
Arto Monaco was born November 15, 1913 in Elizabethtown, New York. He died November 21, 2003 in Upper Jay, New York. He was an artist, theme park designer, toy
designer, and cartoonist. Arto is buried in Mountain View Cemetery located in Upper Jay. His mother was Ida Martin. He is the son of Louis B. Monaco, an Italian
immigrant; Italian restaurant owner and entrepreneur. In 1941, he married Glad Burrell of Au Sable Forks, New York.
</item 28>

<item 29>
Alek Rapoport
Alek Rapoport (November 24, 1933, Kharkiv, Ukraine SSR – February 4, 1997, San Francisco) was a Russian Nonconformist artist, art theorist and teacher.
</item 29>

<item 30>
George Adams (musician)
George Rufus Adams (April 29, 1940 Covington, Georgia – November 14, 1992 New York City) was an American jazz musician who played tenor saxophone, flute and
bass clarinet. He is best known for his work with Charles Mingus, Gil Evans, Roy Haynes and in the quartet he co-led with pianist Don Pullen, featuring bassist
Cameron Brown and drummer Dannie Richmond. He was also known for his idiosyncratic singing.
</item 30>

<item 31>
Connie Clausen
Connie Clausen (born Constance Clausen on June 11, 1923, in Menasha, Wisconsin, and died September 7, 1997, in New York City) was an actress, author, and
literary agent.
</item 31>

<item 32>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 32>

<item 33>
Say Hello 2 Heaven
Cornell wrote ``Say Hello 2 Heaven ''as a tribute to his roommate, Mother Love Bone vocalist Andrew Wood, who at the time had recently died of a heroin
overdose.
</item 33>

<item 34>
Alf Clausen
Alf Heiberg Clausen (born March 28, 1941) is an American film and television composer. He is best known for his work scoring many episodes of "The Simpsons", of
which he had been the sole composer between 1990 and 2017. Clausen has scored or orchestrated music for more than 30 films and television shows, including
"Moonlighting", "The Naked Gun", "ALF" and "Ferris Bueller's Day Off". Clausen received an Honorary Doctorate of Music from the prestigious Berklee College of
Music in 1996.
</item 34>

<item 35>
André Jolivet
André Jolivet (, 8 August 1905 – 20 December 1974) was a French composer. Known for his devotion to French culture and musical thought, Jolivet drew on his
interest in acoustics and atonality, as well as both ancient and modern musical influences, particularly on instruments used in ancient times. He composed in a
wide variety of forms for many different types of ensembles.
</item 35>

<item 36>
Suicide of Jason Altom
Jason Altom (6 October 1971 – 15 August 1998) was a Ph.D. student working in the research group of Nobel laureate Elias James Corey at Harvard University. He
killed himself by taking potassium cyanide in 1998, citing in his suicide note "abusive research supervisors" as one reason for taking his life. Altom was
studying a complex natural product and felt enormous pressure to finish the molecule before starting his academic career.
</item 36>

<item 37>
Quentin Jackson
Quentin "Butter" Jackson (born January 13, 1909 in Springfield, Ohio; died October 2, 1976 in New York City) was an American jazz trombonist. In the early stage
of his career he worked with Cab Calloway and was in the Duke Ellington Orchestra. Later he did notable work with Charles Mingus, Kenny Burrell, and others.
</item 37>

<item 38>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is well known for playing the role of Adam
Kendall on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 38>

<item 39>
I'm Still in Love with You (Al Green album)
I'm Still in Love with You is the fifth studio album by the American gospel and soul singer Al Green, released on October 23, 1972, on Hi Records. Recording
sessions took place during 1972. The album was produced solely by Willie Mitchell. The album peaked at number four on the US "Billboard" 200 and number one on
the US Top R&B/Hip-Hop Albums and produced four singles: "Love and Happiness" which was rated ninety-eight on "Rolling Stones"'s 500 Greatest Songs of All Time
as well as "I'm Still in Love with You" and "Look What You Done for Me" which were top five hits on the US Pop Chart. In 2003, the album was ranked number 285
on the 500 greatest albums of all time by "Rolling Stone".
</item 39>

<item 40>
Laura Hope Crews
Laura Hope Crews (December 12, 1879 -- November 12, 1942) was a leading actress of the American stage in the first decades of the 20th century who is best
remembered today for her later work as a character actress in motion pictures of the 1930s. Her best - known film role was Aunt Pittypat in Gone with the Wind.
</item 40>

<item 41>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 41>

<item 42>
Frédéric Chopin
At the funeral of the tenor Adolphe Nourrit in Paris in 1839, Chopin made a rare appearance at the organ, playing a transcription of Franz Schubert's lied Die
Gestirne. On 26 July 1840 Chopin and Sand were present at the dress rehearsal of Berlioz's Grande symphonie funèbre et triomphale, composed to commemorate the
tenth anniversary of the July Revolution. Chopin was reportedly unimpressed with the composition.
</item 42>

<item 43>
Ernest G. McClain
Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for
his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical
texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian
Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries.
McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic,
music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and
Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides
much of the missing mathematical detail for what scholars often call the Music of the Spheres.
</item 43>

<item 44>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 44>

<item 45>
By the Light of the Silvery Moon (song)
``By The Light of the Silvery Moon ''or`` By the Light of the Silv'ry Moon'' is a popular song. The music was written by Gus Edwards, and the lyrics by Edward
Madden. The song was published in 1909 and first performed on stage by Lillian Lorraine in the Ziegfeld Follies of 1909. It was one of a series of moon -
related Tin Pan Alley songs of the era. The song was also used in the short - lived Broadway show Miss Innocence (September 27 - October 9, 1909) when it was
sung by Frances Farr.
</item 45>

<item 46>
Thinking of Home
Thinking of Home is an album by jazz saxophonist Hank Mobley recorded on July 31, 1970 but not released by the Blue Note label until 1980. It features
performances by Mobley with Woody Shaw, Cedar Walton, Eddie Diehl, Mickey Bass, and Leroy Williams and was Mobley's final recordings for Blue Note, and his 26th
album on the label.
</item 46>

<item 47>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 47>

<item 48>
The Stars and Stripes Forever
In his autobiography, Marching Along, Sousa wrote that he composed the march on Christmas Day, 1896. He was on an ocean liner on his way home from a vacation
with his wife in Europe and had just learned of the recent death of David Blakely, the manager of the Sousa Band. He composed the march in his head and
committed the notes to paper on arrival in the United States. It was first performed at Willow Grove Park, just outside Philadelphia, on May 14, 1897, and was
immediately greeted with enthusiasm. Following an Act of Congress in 1987, it was officially adopted as the national march of the United States of America.
</item 48>

<item 49>
John Paxton
John Paxton (May 21, 1911, Kansas City, Missouri - January 5, 1985, Santa Monica, California) was an American screenwriter. He was married to Sarah Jane, who
worked in public relations for 20th Century Fox.
</item 49>

<item 50>
Frédéric Chopin
Chopin's tombstone, featuring the muse of music, Euterpe, weeping over a broken lyre, was designed and sculpted by Clésinger. The expenses of the funeral and
monument, amounting to 5,000 francs, were covered by Jane Stirling, who also paid for the return of the composer's sister Ludwika to Warsaw. Ludwika took
Chopin's heart in an urn, preserved in alcohol, back to Poland in 1850.[n 9] She also took a collection of two hundred letters from Sand to Chopin; after 1851
these were returned to Sand, who seems to have destroyed them.
</item 50>

<item 51>
Marni Nixon
In 1962, she also sang Wood's high notes in Gypsy. For My Fair Lady in 1964, she again worked with the female lead of the film, Audrey Hepburn, to perform the
songs of Hepburn's character Eliza. Because of her uncredited dubbing work in these films, Time magazine called her`` The Ghostess with the Mostest''.
</item 51>

<item 52>
Emotional Rain
Emotional Rain is the seventh studio album by singer Lee Aaron, released on August 3, 1994 through A&M Records (Canada) and in 1995 through Koch Entertainment
(Europe); it was later reissued in 2004 through Solid Gold Records.
</item 52>

<item 53>
Give My Love to Rose
Give My Love to Rose is a country song by Johnny Cash, which he recorded together with the Tennessee Two at Sun Records under the production of Sam Phillips in
1957. The song was released in August of the same year as the B - side of the single ``Home of the Blues ''(Sun 279), which reached No. 3 in the Country Jockey
charts and No. 5 in the Country & Western Chart.`` Give My Love To Rose'' reached No. 13 in the Country & Western Chart.
</item 53>

<item 54>
Al Viola
Alfred Viola (June 16, 1919 – February 21, 2007) was an American jazz guitarist who worked with Frank Sinatra for 25 years and also played the mandolin on the
soundtrack of the film "The Godfather."
</item 54>

<item 55>
Alfred Mayssonnié
Alfred Mayssonnié, nicknamed "Maysso" (10 February 1884 – 6 September 1914), was a French rugby union player who appeared three times for the country's national
team, and was also the first rugby international from any country to die in action in World War I. A native of Lavernose, a village near Toulouse, he played as
scrum-half and fly-half and is credited to this day by Stade Toulousain as the strategist of the club's first great teams in the early 20th century.
</item 55>

<item 56>
Bouvier Beale
Beale was born on February 13, 1922, in New York City, New York. He was the youngest son of Phelan Beale Sr. and his wife Edith Ewing Bouvier Beale (known as
"Big Edie"), daughter of his father's law partner, John Vernou Bouvier Jr. Beale grew up at Grey Gardens at 3 West End Road in the wealthy Georgica Pond
neighborhood in East Hampton on Long Island. Beale was known as "Buddy" to his friends and family. He attended Westminster School in Simsbury, Connecticut.
</item 56>

<item 57>
George Matthews (musician)
George Matthews (sometimes listed as Georges) (September 23, 1912 in Dominica, British West Indies – June 28, 1982 in New York City) was a jazz trombonist.
</item 57>

<item 58>
Leo Wright
Leo Wright (December 14, 1933 in Wichita Falls, Texas – January 4, 1991 in Vienna) was an American jazz musician who played alto saxophone, flute and clarinet.
He played with Charles Mingus, Kenny Burrell, Johnny Coles, Blue Mitchell and Dizzy Gillespie in the late 1950s, early 1960s and in the late 1970s.
</item 58>

<item 59>
Lloyd Andrews Hamilton
First Lieutenant Lloyd Andrews Hamilton (13 June 1894 – 24 August 1918) was a World War I flying ace credited with ten aerial victories. During five months of
1918 he became an ace with the Royal Air Force (RAF) and then again with the United States Air Service (USAS). Hamilton Air Force Base is named after him.
</item 59>

<item 60>
Robert Walton Goelet
Robert Walton Goelet (March 19, 1880 – May 2, 1941) was a financier and real estate developer in New York City. He was one of the largest property owners in the
city by the time of his death.
</item 60>

<item 61>
Autumn Leaves (painting)
Autumn Leaves (1856) is a painting by John Everett Millais exhibited at the Royal Academy in 1856. It was described by the critic John Ruskin as "the first
instance of a perfectly painted twilight." Millais' wife Effie wrote that he had intended to create a picture that was "full of beauty and without a subject".
</item 61>

<item 62>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 62>

<item 63>
Andrew Lang
Andrew Lang  (31 March 1844 – 20 July 1912 ) was a Scottish poet, novelist, literary critic, and contributor to the field of anthropology. He is best known as a
collector of folk and fairy tales. The Andrew Lang lectures at the University of St Andrews are named after him.
</item 63>

<item 64>
Box of Rain
``Box of Rain ''is a song by the Grateful Dead, from their 1970 album American Beauty. The song was composed by bassist Phil Lesh and lyricist Robert Hunter,
and sung by Lesh. In later years, the song was a favorite and the crowd would shout`` Let Phil sing!'' to hear the song.
</item 64>

<item 65>
Larry Norman
Larry David Norman (April 8, 1947 – February 24, 2008) was an American musician, singer, songwriter, record label owner, and record producer. He is considered
to be one of the pioneers of Christian rock music, and released more than 100 albums.
</item 65>

<item 66>
Tex Beneke
Gordon Lee "Tex" Beneke (February 12, 1914 – May 30, 2000) was an American saxophonist, singer, and bandleader. His career is a history of associations with
bandleader Glenn Miller and former musicians and singers who worked with Miller. His band is also associated with the careers of Eydie Gormé, Henry Mancini and
Ronnie Deauville. Beneke also solos on the recording the Glenn Miller Orchestra made of their popular song "In The Mood" and sings on another popular Glenn
Miller recording, "Chattanooga Choo Choo". Jazz critic Will Friedwald considers Beneke to be one of the major blues singers who sang with the big bands of the
early 1940s.
</item 66>

<item 67>
Autumn
In North America, traditionally autumn starts on September 21 and ends on December 21. It is considered to start with the September equinox (21 to 24 September)
and end with the winter solstice (21 or 22 December). Popular culture in the United States associates Labor Day, the first Monday in September, as the end of
summer and the start of autumn; certain summer traditions, such as wearing white, are discouraged after that date. As daytime and nighttime temperatures
decrease, trees shed their leaves. In traditional East Asian solar term, autumn starts on or around 8 August and ends on or about 7 November. In Ireland, the
autumn months according to the national meteorological service, Met Éireann, are September, October and November. However, according to the Irish Calendar,
which is based on ancient Gaelic traditions, autumn lasts throughout the months of August, September and October, or possibly a few days later, depending on
tradition. In Australia and New Zealand, autumn officially begins on 1 March and ends on 31 May.
</item 67>

<item 68>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 68>

<item 69>
June Rochelle
June Rochelle is an American contemporary gospel singer, songwriter, executive media producer, editor, and talent scout from Indianapolis, Indiana. Her music
infuses gospel, soul, pop, r&b, and jazz. Her debut album, "Changing Places", garnered a Grammy ballot. Her next albums are "Play This", and "June Rochelle
Christmas" ' Rochelle is the first African-American to headline ABC's-RTV6 Circle of Lights. She was previously a backing vocalist for Diana Ross and Celine
Dion. June Rochelle is also the founder of "Good Deeds People" a "public-benefit" charity and June Rochelle Media.
</item 69>

<item 70>
Happy Birthday to You
None of the early appearances of the ``Happy Birthday to You ''lyrics included credits or copyright notices. The Summy Company registered a copyright in 1935,
crediting authors Preston Ware Orem and Mrs. R. R. Forman. In 1988, Warner / Chappell Music purchased the company owning the copyright for US $25 million, with
the value of`` Happy Birthday'' estimated at US $5 million. Based on the 1935 copyright registration, Warner claimed that the United States copyright will not
expire until 2030, and that unauthorized public performances of the song are illegal unless royalties are paid to Warner. In one specific instance in February
2010, these royalties were said to amount to US $700. By one estimate, the song is the highest - earning single song in history, with estimated earnings since
its creation of US $50 million. In the European Union, the copyright for the song expired on January 1, 2017.
</item 70>

<item 71>
Lee Aaron (album)
Lee Aaron is the self-titled fourth studio album by singer Lee Aaron, released on 17 February 1987 through Attic Records; a remastered edition was reissued in
2002 through Unidisc Music. It is Aaron's third-highest charting album, reaching No. 39 on the Canadian albums chart and remaining on that chart for seventeen
weeks, as well as reaching the top 60 in three other countries. Two singles reached the Canadian singles chart: "Only Human" at No. 44 and "Goin' Off the Deep
End" at No. 93.
</item 71>

<item 72>
I'm Leaving It Up to You
``I'm Leaving It Up to You ''Single by Dale & Grace from the album I'm Leaving It Up to You B - side`` Stop and Think It Over'' Released September 1963 Format
45 rpm Recorded 1963 Genre Pop, doo - wop Length 2: 13 Label Montel Songwriter (s) Don F. Harris, Dewey Terry Producer (s) Sam Montel Dale & Grace singles
chronology ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964) ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964)
</item 72>

<item 73>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 73>

<item 74>
Lakshminath Bezbaroa
Lakshminath Bezbaroa has however confirmed in his auto-biography that he was born in the autumn on a full-moon night, on which ""Lakhmi Puja"" ( A Hindu
festival of worship of Goddess Lakhmi) is celebrated in India, and to mark the coincidence, he was named by his parents as ""Lakshminath"" ( A name for Vishnu,
the Hindu God and husband of Goddess Lakhmi). This autumn-festival celebrated in the full-moon of Ashvin usually falls in the month of October in any year. As
per a NASA web-site data, there was only one full-moon day in the month of November 1868 and that was on 30th but that was not the day of celebration of
"Lakshmi puja" in that year. Presently, the Assam Sahitya Sabha has settled on a date "14th October,1864", that was a full-moon night of Lakshmi Puja in
India,for his date of birth.
</item 74>

<item 75>
Adriana Caselotti
Adriana Caselotti Caselotti in 1937 (1916 - 05 - 06) May 6, 1916 Bridgeport, Connecticut, U.S. January 18, 1997 (1997 - 01 - 18) (aged 80) Los Angeles,
California, U.S. Cause of death Respiratory failure from lung cancer Resting place Ashes scattered at Newport Beach, California Nationality American Occupation
Actress, voice actress, singer Years active 1932 -- 1997 Notable work Original voice of Princess Snow White in Disney's Snow White and the Seven Dwarfs (1937)
Spouse (s) Robert Chard (m. 1945 --?; divorced) Norval Mitchell (m. 1952; his death 1972) Dr. Joseph Dana Costigan (m. 1972; his death 1982) Florian St. Pierre
(m. 1989 --?; divorced) Parent (s) Guido Caselotti (father) Maria Orefice (mother) Relatives Louise Caselotti (older sister) Awards Disney Legend (1994)
</item 75>

<item 76>
Ellen Dickson
Ellen Dickson (18194 July 1878) was an English composer who also used the pseudonym Dolores Dickson. She was born in Woolwich, England and died in Lyndhurst,
England.
</item 76>

<item 77>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 77>

<item 78>
August Rush
Except for ``Dueling Guitars '', all of August's guitar pieces were played by American guitarist - composer Kaki King. King's hands are used in close - ups for
August Rush.
</item 78>

<item 79>
Antonio Vivaldi
Antonio Lucio Vivaldi (Italian: (anˈtɔːnjo ˈluːtʃo viˈvaldi); 4 March 1678 -- 28 July 1741) was an Italian Baroque musical composer, virtuoso violinist,
teacher, and cleric. Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across
Europe. He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas.
His best - known work is a series of violin concertos known as the Four Seasons.
</item 79>

<item 80>
Stevie Wonder
Wonder was put in the care of producer and songwriter Clarence Paul, and for a year they worked together on two albums. Tribute to Uncle Ray was recorded first,
when Wonder was still 11 years old. Mainly covers of Ray Charles's songs, it included a Wonder and Paul composition, ``Sunset ''. The Jazz Soul of Little Stevie
was recorded next, an instrumental album consisting mainly of Paul's compositions, two of which,`` Wondering'' and ``Session Number 112 '', were co-written with
Wonder. Feeling Wonder was now ready, a song,`` Mother Thank You'', was recorded for release as a single, but then pulled and replaced by the Berry Gordy song
``I Call It Pretty Music, But the Old People Call It the Blues ''as his début single; released summer 1962, it almost broke into the Billboard 100, spending one
week of August at 101 before dropping out of sight. Two follow - up singles,`` Little Water Boy'' and ``Contract on Love '', both had no success, and the two
albums, released in reverse order of recording -- The Jazz Soul of Little Stevie in September 1962 and Tribute to Uncle Ray in October 1962 -- also met with
little success.
</item 80>

<item 81>
Summer Soft
Summer Soft is an album by American trumpeter Blue Mitchell recorded in 1977 and released on the Impulse! label in 1978.
</item 81>

<item 82>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 82>

<item 83>
George Coe
George Coe (May 10, 1929 -- July 18, 2015) was an American stage, film and television actor and voice artist. He did voice - over work in video games, movies
and TV shows. He was a cast member for the first season of Saturday Night Live and voiced Woodhouse in Archer.
</item 83>

<item 84>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 84>

<item 85>
Louis F. Burns
Louis Francis Burns (January 2, 1920 – May 20, 2012) (Osage) was an American historian, author, and teacher, a leading expert on the history, mythology and
culture of the Osage Nation. Burns wrote more than a dozen books and scholarly works on the Osage people. In 2002 he was inducted into the Oklahoma Historians
Hall of Fame.
</item 85>

<item 86>
Ernest K. Gann
Ernest Kellogg Gann (October 13, 1910 – December 19, 1991) was an American aviator, author, sailor, and conservationist. He is known for his novels "Island in
the Sky" and "The High and the Mighty" and his classic memoir of early commercial aviation "Fate Is the Hunter", all of which were made into major motion
pictures.
</item 86>

<item 87>
Peter Altenberg
Peter Altenberg (9 March 1859 – 8 January 1919) was a writer and poet from Vienna, Austria. He was key to the genesis of early modernism in the city.
</item 87>

<item 88>
Mamie Smith
On February 14, 1920, Smith recorded "That Thing Called Love" and "You Can't Keep a Good Man Down" for Okeh Records, in New York City, after African-American
songwriter and bandleader Perry Bradford persuaded Fred Hagar to break the color barrier in black music recording. Okeh records would go on to record many
iconic songs by black musicians. Although this was the first recording by a black blues singer, the backing musicians were all white. Hagar had received threats
from Northern and Southern pressure groups saying they would boycott the company if he recorded a black singer. Despite these threats the record was a
commercial success and opened the door for more black musicians to record.
</item 88>

<item 89>
Happy Birthday to You
None of the early appearances of the ``Happy Birthday to You ''lyrics included credits or copyright notices. The Summy Company registered a copyright in 1935,
crediting authors Preston Ware Orem and Mrs. R. R. Forman. In 1988, Warner / Chappell Music purchased the company owning the copyright for US $25 million, with
the value of`` Happy Birthday'' estimated at US $5 million. Based on the 1935 copyright registration, Warner claimed that the United States copyright will not
expire until 2030, and that unauthorized public performances of the song are illegal unless royalties are paid to Warner. In one specific instance in February
2010, the royalty for a single use was said to be US $700. By one estimate, the song is the highest - earning single song in history, with estimated earnings
since its creation of US $50 million. In the European Union, the copyright for the song expired on January 1, 2017.
</item 89>

<item 90>
Larry Richardson
Larry Richardson (August 9, 1927- June 17, 2007) was an American bluegrass and old time banjoist and guitarist from Galax, Virginia. He is known for his work
with the Lonesome Pine Fiddlers, Bill Monroe and His Bluegrass Boys, and the Blue Ridge Boys.
</item 90>

<item 91>
Mississippi Joe Callicott
Callicott was born in Nesbit, Mississippi, United States. In 1929 he played second guitar in Garfield Akers' duet recording, "Cottonfield Blues". His "Love Me
Baby Blues" has been covered by various artists, e.g. (under the title of "France Chance") by Ry Cooder. Arhoolie Records recorded Callicott commercially in the
mid-1960s. Some of his 1967 recordings (recorded by the music historian, George Mitchell) were re-released in 2003, on the Fat Possum record label. His best
known recordings are "Great Long Ways From Home" and "Hoist Your Window and Let Your Curtain Down". Callicott also recorded, as noted by one music journalist,
"his lilting "Fare Thee Well Blues.""
</item 91>

<item 92>
Paul-Louis Halley
The inquest into the death of Paul-Louis Halley took place in Oxford, England, in late October 2005. A jury returned a verdict of accidental death.
</item 92>

<item 93>
Emmett Williams
Emmett Williams (4 April 1925 – 14 February 2007) was an American poet and visual artist. He was married to British visual artist Ann Nöel.
</item 93>

<item 94>
Graeme Goodall
Graeme Goodall (1932 – 3 December 2014) was an Australian recording engineer and record label owner who was a key figure in the early days of Jamaica's
recording industry, constructing several of the Island's studios, co-founding Island Records, and operating other labels in the United Kingdom releasing
Jamaican music.
</item 94>

<item 95>
Joe Ah Chan
Joe Ah Chan ("Chan Hock Joe") (1882–14 December 1959) was a New Zealand greengrocer, horticulturist and wine-maker. He was born in Guangdong Province, China on
1882.
</item 95>

<item 96>
Boyd Kirkland
Boyd Douglas Kirkland (November 4, 1950 – January 27, 2011) was an American television director of animated cartoons. He was best known for his work on "X-Men
Evolution". His other famous works included "". He suffered from idiopathic pulmonary fibrosis (IPF) and interstitial lung disease (ILD). While in ICU at Ronald
Reagan UCLA Medical Center, he died waiting for a lung transplant on January 27, 2011. He has a book dedicated to him called Guardians of the Galaxy cosmic
team-up.
</item 96>

<item 97>
Flora L. Thornton
Flora Laney Thornton (November 1, 1913 – May 7, 2010) was an American Broadway actress and philanthropist from Los Angeles, California.
</item 97>

<item 98>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 98>

<item 99>
Margaret McWade
Two years after performing in her last movie, Margaret McWade died on April 1, 1956, in Los Angeles at the age of 83. She was buried in her hometown of Chicago,
Illinois, in the Rosehill Cemetery.
</item 99>

<item 100>
Lucilla Andrews
Lucilla Matthew Andrews Crichton (born 20 November 1919 in Suez, Egypt – d. 3 October 2006 in Edinburgh, Scotland) was a British writer of 33 romance novels
from 1954 to 1996, she signed as Lucilla Andrews specialised in hospital romances, and under the pen names Diana Gordon and Joanna Marcus published her first
mystery romances.
</item 100>
=== END ITEM id=fa9e14d2efe3f607 ===

=== ITEM id=e3ef0b12f9fa093e ===
Gold sentences and facts:
Sentence 0: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 0.0: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen.
  Fact 0.1: The Definitive Collection features five hits by the Raspberries, a power pop group which Eric Carmen led in the early 1970s.
  Fact 0.2: The Definitive Collection contains Eric Carmen's versions of two major hits which he wrote for Shaun Cassidy.
  Fact 0.3: The Definitive Collection contains two popular songs from the movie 'Dirty Dancing'.
  Fact 0.4: The Definitive Collection contains Eric Carmen's greatest hit, 'All By Myself'.
Sentence 1: Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US "Billboard" Hot 100 and number three in South Africa) and "All For Love".
  Fact 1.0: Tonight You're Mine is a 1980 album by Eric Carmen.
  Fact 1.1: There is speculation that the title of Tonight You're Mine was inspired by the opening line in the Shirelles song 'Will You Still Love Me Tomorrow', though this is not confirmed.
  Fact 1.2: Tonight You're Mine peaked at #160 on the Billboard album chart.
  Fact 1.3: Tonight You're Mine contained the singles 'It Hurts Too Much' and 'All For Love'.
  Fact 1.4: 'It Hurts Too Much' reached #75 on the US Billboard Hot 100 and number three in South Africa.
Sentence 2: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 2.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina.
  Fact 2.1: Gold Hill is near the Cabarrus County line.
  Fact 2.2: Gold Hill is situated near the Yadkin River.
  Fact 2.3: Gold Hill is served by U.S. Highway 52 and Old Beatty Ford Road.
  Fact 2.4: Gold was found in Gold Hill, a small town outside Salisbury, in the 19th century.
Sentence 3: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 3.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States.
  Fact 3.1: The population of Cleveland was 871 at the 2010 census.

Retrieved items:
<item 1>
You Were Mine
"You Were Mine" is a song recorded by American country music group Dixie Chicks. It was released in December 1998 as the fourth single from the album "Wide Open
Spaces". The song hit number one on the U.S. Country singles chart, spending two weeks there in March 1999. It also placed 34th on the Billboard Hot 100 Pop
singles chart, and reached third place on Canada's country music chart.
</item 1>

<item 2>
Beach City, Ohio
Beach City is a village in Stark County, Ohio, United States. The population was 1,033 at the 2010 census. It is part of the Canton-Massillon, OH Metropolitan
Statistical Area.
</item 2>

<item 3>
Lake Ontario
Lake Ontario is one of the five Great Lakes of North America. It is surrounded on the north, west, and southwest by the Canadian province of Ontario, and on the
south and east by the American state of New York, whose water boundaries meet in the middle of the lake. Ontario, Canada's most populous province, was named for
the lake. Many of Ontario's most populous cities, including Toronto, Canada's most populous city, and Hamilton, are on the lake's northern or western shores. In
the Huron language, the name Ontarí'io means "Lake of Shining Waters". Its primary inlet is the Niagara River from Lake Erie.  The last in the Great Lakes
chain, Lake Ontario serves as the outlet to the Atlantic Ocean via the Saint Lawrence River. It is the only Great Lake not to border the state of Michigan.
</item 3>

<item 4>
Linndale, Ohio
Linndale is the smallest village in Cuyahoga County, Ohio, United States. It is landlocked, surrounded by the cities of Cleveland and Brooklyn. According to the
2010 census, the village achieved the second highest growth rate in Cuyahoga County: 53% as the population increased from 117 to 179, although the last house
was built in 1968 and there are only 37 residential addresses.
</item 4>

<item 5>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 5>

<item 6>
Claridon, Marion County, Ohio
Claridon is an unincorporated community in Marion County, Ohio, United States. Claridon is located on Ohio State Route 95, east of Marion, between Marion and
Mt. Gilead. The community is served by River Valley Local School District.
</item 6>

<item 7>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 7>

<item 8>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 8>

<item 9>
Blooming Grove, Ohio
Blooming Grove is an unincorporated community in northeastern North Bloomfield Township, Morrow County, Ohio, United States. The community is located at the
junction of State Route 97 and Morrow County Road 20. The nearest city is Galion, Ohio, located to the northwest. Mount Gilead, the county seat of Morrow
County, is located southwest of Blooming Grove on State Route 61.
</item 9>

<item 10>
Lorain City School District
The Lorain City School District is a public school district serving the city of Lorain, Ohio, which is located 25 miles west of Cleveland. The district is the
tenth largest urban school district in the State of Ohio.
</item 10>
=== END ITEM id=e3ef0b12f9fa093e ===

=== ITEM id=836f1d82f1436695 ===
Gold sentences and facts:
Sentence 0: In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors. In the following season, under coach Luis, Barcelona won the Copa del Rey, beating Real Madrid. However, Maradona's time with Barcelona was short-lived and he soon left for Napoli. At the start of the 1984–85 season, Terry Venables was hired as manager and he won La Liga with noteworthy displays by German midfielder Bernd Schuster. The next season, he took the team to their second European Cup final, only to lose on penalties to Steaua Bucureşti during a dramatic evening in Seville.
  Fact 0.0: In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors
  Fact 0.1: In the following season, under coach Luis, Barcelona won the Copa del Rey
  Fact 0.2: In the following season, Barcelona beat Real Madrid in the Copa del Rey
  Fact 0.3: Maradona's time with Barcelona was short-lived
  Fact 0.4: Maradona soon left Barcelona for Napoli
  Fact 0.5: At the start of the 1984–85 season, Terry Venables was hired as Barcelona's manager
  Fact 0.6: Under Venables, Barcelona won La Liga
  Fact 0.7: German midfielder Bernd Schuster had noteworthy displays in Barcelona's La Liga win
  Fact 0.8: The next season, Barcelona took the team to their second European Cup final
  Fact 0.9: Barcelona lost that European Cup final on penalties to Steaua Bucureşti
  Fact 0.10: The European Cup final was held during a dramatic evening in Seville
Sentence 1: The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they believe to be the best player of all time.
  Fact 1.0: The Iglesia Maradoniana (literally 'Maradonian Church') is a religion
  Fact 1.1: The Iglesia Maradoniana was created by fans of the retired Argentine football player Diego Maradona
  Fact 1.2: Its creators believe Diego Maradona to be the best player of all time

Retrieved items:
<item 1>
FC Barcelona
Barcelona Full name Futbol Club Barcelona Nickname (s) Barça or Blaugrana (team) Culés or Barcelonistas (supporters) Blaugranes or Azulgranas (supporters) Short
name FCB Founded 29 November 1899; 117 years ago (1899 - 11 - 29) as Foot - Ball Club Barcelona Ground Camp Nou Ground Capacity 99,354 President Josep Maria
Bartomeu Coach Ernesto Valverde League La Liga 2016 -- 17 La Liga, 2nd Website Club website Home colours Away colours Third colours Current season
</item 1>

<item 2>
FC Barcelona
On 4 January 2016, Barcelona's transfer ban ended. The same day, they registered 77 players across all categories and ages, and both last summer signings Arda
Turan and Aleix Vidal became eligible to play with the first team. On 10 February, qualifying for the sixth Copa del Rey final in the last eight seasons, Luis
Enrique’s Barcelona broke the club's record of 28 consecutive games unbeaten in all competitions set by Guardiola’s team in the 2010–11 season, with a 1–1 draw
with Valencia in the second leg of the 2015–16 Copa del Rey.
</item 2>

<item 3>
José Quirante
He played for FC Barcelona and Real Madrid. When playing for Real, he did not give up his attachment to Barcelona. He was the first footballer to play for the
two rivals.
</item 3>

<item 4>
UEFA Men's Player of the Year Award
Year Player Club UEFA Best Player in Europe Award 2010 -- 11 Lionel Messi Barcelona 2011 -- 12 Andrés Iniesta Barcelona 2012 -- 13 Franck Ribéry Bayern Munich
2013 -- 14 Cristiano Ronaldo Real Madrid 2014 -- 15 Lionel Messi Barcelona 2015 -- 16 Cristiano Ronaldo Real Madrid UEFA Men's Player of the Year Award 2016 --
17 Cristiano Ronaldo Real Madrid
</item 4>

<item 5>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 5>

<item 6>
FC Barcelona
In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors. In the following season, under coach Luis, Barcelona won the
Copa del Rey, beating Real Madrid. However, Maradona's time with Barcelona was short-lived and he soon left for Napoli. At the start of the 1984–85 season,
Terry Venables was hired as manager and he won La Liga with noteworthy displays by German midfielder Bernd Schuster. The next season, he took the team to their
second European Cup final, only to lose on penalties to Steaua Bucureşti during a dramatic evening in Seville.
</item 6>

<item 7>
Mido (footballer)
Mido started his career with Zamalek in Egypt in 1999. He left the club for Gent of Belgium in 2000, where he won the Belgian Ebony Shoe. This led to a move to
Dutch side Ajax in 2001, from where he joined Celta Vigo on loan in 2003. His next destination was Marseille in France and he left them for Italian side Roma in
2004. He joined English side Tottenham Hotspur on an 18 - month loan in 2005 and eventually joined the club permanently in 2006. He left the club in 2007 to
join Middlesbrough, from whom he joined Wigan Athletic, Zamalek, West Ham United and Ajax on loan. In 2011, he rejoined Zamalek, before joining Barnsley in
2012. He also played for Egypt 51 times, scoring 20 goals. Mido retired from football in June 2013.
</item 7>

<item 8>
Julio César Benítez
Julio César Benítez Amodeo (October 1, 1940 – April 6, 1968) was an Uruguayan footballer, known for his time in FC Barcelona from 1961 until his surprising
death in 1968.
</item 8>

<item 9>
Iglesia Maradoniana
The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they
believe to be the best player of all time.
</item 9>

<item 10>
David Beckham
As the summer 2003 transfer window approached, Manchester United appeared keen to sell Beckham to Barcelona and the two clubs even announced that they reached a
deal for Beckham's transfer, but instead he joined reigning Spanish champions Real Madrid for €37 million on a four-year contract. Beckham was the latest
signing in the Galácticos era of global stars signed by club president Florentino Pérez every summer. The news came as a bitter blow to the newly elected
Barcelona president Joan Laporta, who based much of his presidential campaign on signing Beckham. Though announced in mid-June, the transfer was completed on 1
July 2003, making him the third Englishman to play for the club, after Laurie Cunningham and Steve McManaman. Following a successful medical on 2 July, Beckham
was unveiled in front of 500 accredited journalists from 25 countries at Real's basketball facility, where he was handed the famous white shirt by club legend
Alfredo Di Stéfano. Although Beckham had worn the number seven shirt for Manchester United and England, he was unable to wear it at Madrid as it was assigned to
club captain Raúl.
</item 10>
=== END ITEM id=836f1d82f1436695 ===
