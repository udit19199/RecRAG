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

=== ITEM id=274b6639e2f590a4 ===
Gold sentences and facts:
Sentence 0: Aram Saroyan (born September 25, 1943) is an American poet, novelist, biographer, memoirist and playwright, who is especially known for his minimalist poetry, famous examples of which include the one-word poem "lighght" and a one-letter poem comprising a four-legged version of the letter "m".
  Fact 0.0: Aram Saroyan was born on September 25, 1943.
  Fact 0.1: Aram Saroyan is an American poet.
  Fact 0.2: Aram Saroyan is an American novelist.
  Fact 0.3: Aram Saroyan is an American biographer.
  Fact 0.4: Aram Saroyan is an American memoirist.
  Fact 0.5: Aram Saroyan is an American playwright.
  Fact 0.6: Aram Saroyan is especially known for his minimalist poetry.
  Fact 0.7: A famous example of Aram Saroyan's minimalist poetry is the one-word poem "lighght".
  Fact 0.8: A famous example of Aram Saroyan's minimalist poetry is a one-letter poem comprising a four-legged version of the letter "m".
Sentence 1: Dr. Edward Keonjian (14 August 1909 – 6 September 1999) was a prominent engineer, an early leader in the field of low-power electronics, the father of microelectronics.
  Fact 1.0: Dr. Edward Keonjian was born on 14 August 1909.
  Fact 1.1: Dr. Edward Keonjian died on 6 September 1999.
  Fact 1.2: Dr. Edward Keonjian was a prominent engineer.
  Fact 1.3: Dr. Edward Keonjian was an early leader in the field of low-power electronics.
  Fact 1.4: Dr. Edward Keonjian was the father of microelectronics.

Retrieved items:
<item 1>
Edward Keonjian
Dr. Edward Keonjian (14 August 1909 – 6 September 1999) was a prominent engineer, an early leader in the field of low-power electronics, the father of
microelectronics.

 In 1954 Keonjian designed the world's first solar-powered, pocket-sized radio transmitter.

 In 1959 Keonjian designed the first prototype of integrated circuit.

 In 1963 he organized the world's first international symposium on low-power electronics.

 Later on Keonjian collaborated with NASA astronaut Neil Armstrong as chief of failure analysis on the Apollo 11 project.
</item 1>

<item 2>
Levan of Imereti
Levan (Georgian: ლევანი ) (1573–1590), of the Bagrationi Dynasty, was a king of Imereti from 1585 to 1588.

 He succeeded on the death of his father, George II, in 1585 when he was twelve years old.

 With his ascend to the throne, Leon faced a revolt by his own uncle, Constantine, who defied the royal authority and took control of Upper Imereti.

 Leon made an alliance with the Mingrelian prince Mamia IV Dadiani, married his sister Marekhi, and forced Constantine to surrender in 1587.

 A year later, Imereti was invaded by Simon I, the resurgent king of Kartli in eastern Georgia, who sought to reunify all Georgian lands under his crown.

 Leon was forced to flee to the highland province of Lechkhumi, but was soon able to resume the throne after Simon had to return to Kartli.
</item 2>

<item 3>
Aram Saroyan
Aram Saroyan (born September 25, 1943) is an American poet, novelist, biographer, memoirist and playwright, who is especially known for his minimalist poetry,
famous examples of which include the one-word poem "lighght" and a one-letter poem comprising a four-legged version of the letter "m".
</item 3>

<item 4>
Levan of Imereti
However, Leon soon quarreled with his brother-in-law Mamia IV Dadiani who defeated the king and imprisoned him at Fort Shkheti, Mingrelia, where he died in
1590.
</item 4>

<item 5>
Aaron McCreary
Aaron Monroe "Mac" McCreary (September 15, 1892 – ?)

 was an American football, basketball, and baseball player, coach, and college athletics administrator.

 He served as the head football coach at Tempe State Teachers College, known at Arizona State Teachers College by 1929 and now called Arizona State University,
compiling a career college football record of 25–17–4.

 McCreary was also the head basketball coach at Tempe/Arizona State Teachers from 1923 to 1930 and at Arizona State Teacher's College of Flagstaff, now Northern
Arizona University, amassing a career college basketball record of 140–149.

 In addition, he coached baseball at Tempe/Arizona State Teachers (1924–1926, 1928, 1930–1931) and at Arizona State Teacher's Flagstaff in 1959, tallying a
career college baseball mark of 22–56–1.
</item 5>

<item 6>
Roy Khan
Roy Sætre Khantatat (born March 12, 1970), is a Norwegian singer-songwriter.

 Commonly known as Roy Khan or simply Khan, he was the lead vocalist for the symphonic power metal band Kamelot from 1997 to his departure in 2011.

 He co-wrote most of Kamelot's songs with the band's guitarist and founder Thomas Youngblood during his tenure.

 Prior to joining Kamelot, Khan was lead singer for the Norwegian progressive metal band Conception from 1991 until 1997 when they disbanded.
</item 6>

<item 7>
Edmund Mortimer, 5th Earl of March
Edmund de Mortimer, 5th Earl of March and 7th Earl of Ulster (6 November 1391 – 18 January 1425) was an English nobleman.

 A great-great-grandson of King Edward III of England, he was heir presumptive to King Richard II of England, his first cousin twice removed, when Richard II
was deposed in favour of Henry IV.

 Edmund Mortimer's claim to the throne was the basis of rebellions and plots against Henry IV and his son Henry V, and was later taken up by the House of York
in the Wars of the Roses, though Mortimer himself was an important and loyal vassal of Henry V and Henry VI.

 Edmund Mortimer was the last Earl of March of the Mortimer family.
</item 7>

<item 8>
Orson Scott Card
Orson Scott Card (born August 24, 1951) is an American novelist, critic, public speaker, essayist, and columnist.

 He writes in several genres but is known best for science fiction.

 His novel "Ender's Game" (1985) and its sequel "Speaker for the Dead" (1986) both won Hugo and Nebula Awards, making Card the only author to win both science
fiction's top U.S. prizes in consecutive years.

 A feature film adaptation of "Ender's Game", which Card co-produced, was released in late October 2013 in Europe and on November 1, 2013, in North America.
</item 8>

<item 9>
My Name Is Aram
My Name is Aram is a book of short stories by William Saroyan first published in 1940.

 The stories detail the exploits of Aram Garoghlanian, a boy of Armenian descent growing up in Fresno, California, and the various members of his large family.

 This book is assigned reading in some schools.
</item 9>

<item 10>
Ernest Augustus, King of Hanover
Ernest Augustus (5 June 1771 – 18 November 1851) was King of Hanover from 20 June 1837 until his death.

 He was the fifth son and eighth child of King George III of the United Kingdom and Hanover.

 As a fifth son, Ernest seemed unlikely to become a monarch, but none of his four elder brothers had a legitimate son who survived infancy.

 The Salic Law, which barred succession to or through a female, prevailed in Hanover; therefore, when his elder brother King William IV died in 1837, Ernest
succeeded him as King of Hanover.

 In the United Kingdom the succession to the monarchy was determined by primogeniture and his niece Victoria succeeded to the throne, thus ending the personal
union between the British Isles and Hanover that had existed since 1714.
</item 10>

<item 11>
Strawberry Saroyan
Strawberry Saroyan (born 1970) is a journalist and author.

 The daughter of Aram Saroyan and granddaughter of playwright William Saroyan and actress Carol Matthau, she spent her childhood in Bolinas, California.

 She has a sister named Cream.

 She writes for the New York Times Style section and is the author of "".
</item 11>

<item 12>
Edmund Mortimer, 2nd Baron Mortimer
Edmund Mortimer, 2nd Lord Mortimer (1251 – 17 July 1304) was the second son and eventual heir of Roger Mortimer, 1st Baron Mortimer.

 His mother was Maud de Braose.

 As a younger son, Edmund had been intended for clerical or monastic life, and had been sent to study at Oxford University.
</item 12>

<item 13>
Benedict Arnold
Benedict Arnold (January 14, 1741 [O.S. January 3, 1740] June 14, 1801) was a general during the American Revolutionary War, who fought for the American
Continental Army, and later defected to the British Army.

 While a general on the American side, he obtained command of the fortifications at West Point, New York (which after 1802 would become the site of the U.S.
Military Academy), overlooking the cliffs at the Hudson River (upriver from British-occupied New York City), and planned to surrender them to British forces.

 This plan was exposed in September 1780.

 He was commissioned into the British Army as a brigadier general.
</item 13>

<item 14>
Daron Malakian
Daron Vartan Malakian (Armenian: Տարօն/Տարոն Վարդան Մալաքեան, born July 18, 1975) is an Armenian–American singer-songwriter, multi-instrumentalist, and record
producer.

 He is best known as the guitarist, songwriter and second vocalist of the rock band System of a Down and as the lead vocalist, lead guitarist and songwriter of
the band Scars on Broadway.

 Like the rest of the Hollywood-based band System of a Down, he is of Armenian ancestry, but he is the only member to have been born in the United States.

 Daron Malakian is known for his distinctive playing and is ranked 40th in Loudwire's list of "Top 50 Hard Rock + Metal Guitarists Of All Time" and #11 in
MusicRadar's poll, "The 20 Greatest Metal Guitarists Ever".

 He is placed 30th in Guitar World's List of The 100 Greatest Heavy Metal Guitarists of All Time.
</item 14>

<item 15>
David M. Arden
David M. Arden (born September 6, 1949) is an American concert pianist whose performing and recording career has focused predominantly on contemporary and
American classical repertoire, including premiere performances and first recordings of piano works by a number of notable contemporary composers, such as Henryk
Górecki, Luciano Berio, Earle Brown, Carson Kievman and David Lang.

 The Russian composer Galina Ustvolskaya named Arden's recording of her 12 Preludes for Piano as her preferred recording of that work.
</item 15>

<item 16>
Ted Kooshian
Ted Kooshian (born October 8, 1961) is an American jazz pianist, keyboardist, and composer, who has performed with Aretha Franklin, Chuck Berry, Marvin
Hamlisch, Sarah Brightman, Il Divo, and Blood, Sweat, and Tears.

 Kooshian has played in many Broadway pit orchestras, and has been a member of the Ed Palermo Big Band since 1994.

 Originally from San Jose, California, Kooshian has been performing since the 1980s.
</item 16>

<item 17>
John Bowman (pioneer)
Col. John (Johannes) Bowman (17 December 1738 – May 4, 1784) was an 18th-century American pioneer, colonial militia officer and sheriff, the first appointed in
Lincoln County, Kentucky.

 In 1781 he also presided as a justice of the peace over the first county court held in Kentucky.

 The first county-lieutenant and military governor of Kentucky County during the American Revolutionary War, Col. Bowman also, served in the American
Revolution, many times, second in command to General George Rogers Clark, during the Illinois Campaign, which, at the time, doubled the size of the United
States.
</item 17>

<item 18>
Lord Cardross
Lord Cardross is a title in the Peerage of Scotland, since 1695 a subsidiary title of the earldom of Buchan.

 It was created in 1606 for John Erskine, 18th Earl of Mar, with remainder to his heirs male and assignees whatsoever and with the power to nominate his
successor.

 In 1617 he nominated his second son by his second wife, Henry Erskine, Master of Cardross, to be his successor in the lordship of Cardross.

 The Earl of Mar died in 1634 and was succeeded in the earldom of Mar by his son by his first wife, John, and in the lordship of Cardross by his grandson David
Erskine, the second Lord Cardross, the son of Henry, Master of Cardross, who had died in 1628.

 The second Lord was a supporter of The Engagement and was barred from sitting in Parliament in 1649.

 He was succeeded by his eldest son, the third Lord.

 He emigrated to North America to escape religious persecution and established a colony in what is now Carolina.
</item 18>

<item 19>
Lord Cardross
His son, the fourth Lord, succeeded his kinsman in the earldom of Buchan in 1695.

 However, it was not until 1698 that his claim was established by the Scottish Parliament.

 For further history of the title, see Earl of Buchan.
</item 19>

<item 20>
Edmund Mortimer (1302–1331)
Sir Edmund Mortimer (1302/1303 – 16 December 1331) was the eldest son of Roger Mortimer, 1st Earl of March and Joan de Geneville, 2nd Baroness Geneville.

 By his wife Elizabeth de Badlesmere he was the father of Roger Mortimer, 2nd Earl of March.

 Though Edmund survived his father by one year, he did not inherit his father's lands and titles as they were forfeited to the Crown and his son only reacquired
them gradually.
</item 20>
=== END ITEM id=274b6639e2f590a4 ===

=== ITEM id=6c266b0f3aeecf3d ===
Gold sentences and facts:
Sentence 0: Semyon Aronovich Gershgorin (August 24, 1901 – May 30, 1933) was a Soviet (born in Pruzhany, Belarus, Russian Empire) mathematician.
  Fact 0.0: Semyon Aronovich Gershgorin was born on August 24, 1901.
  Fact 0.1: Semyon Aronovich Gershgorin died on May 30, 1933.
  Fact 0.2: Semyon Aronovich Gershgorin was Soviet.
  Fact 0.3: Semyon Aronovich Gershgorin was born in Pruzhany, Belarus, Russian Empire.
  Fact 0.4: Semyon Aronovich Gershgorin was a mathematician.
Sentence 1:  He was a mathematician noted for his work on the decidability of various algebraic groups. Malcev algebras (generalisations of Lie algebras) are named after him.
  Fact 1.0: Semyon Aronovich Gershgorin was a mathematician.
  Fact 1.1: Semyon Aronovich Gershgorin was noted for his work on the decidability of various algebraic groups.
  Fact 1.2: Malcev algebras are generalisations of Lie algebras.
  Fact 1.3: Malcev algebras are named after Semyon Aronovich Gershgorin.

Retrieved items:
<item 1>
Gene Mako
His father, Bartholomew Mako (Hungarian: "Makó Bertalan" ), graduated from the Budapest Academy of Fine Arts in 1914.

 He started to work as a draftsman for his mentor Viktor Madarász.

 He was an avid soccer player himself.

 He fought in World War I.

 After the war, he left Hungary with his wife, Georgina Elizabeth Farkas Mako (Hungarian: "Makó Farkas Erzsébet Georgina" ) and only son, traveling first to
Italy, then stopping for three years in Buenos Aires, Argentina, before settling in Los Angeles, California.

 There he created works for public places like churches, libraries and post offices.

 Gene attended to the Glendale High School and the University of Southern California although he was offered a Hungarian University Scholarship in the meantime.

 He quit before graduation.
</item 1>

<item 2>
Nicolai V. Krylov
Nicolai Vladimirovich Krylov (Russian: Никола́й Влади́мирович Крыло́в ; born 5 June 1941) is a Russian mathematician specializing in partial differential
equations, particularly stochastic partial differential equations and diffusion processes.

 Krylov studied at Lomonosov University, where he in 1966 under E. B. Dynkin attained a doctoral candidate title (similar to a PhD) and in 1973 a Russian
doctoral degree (somewhat more prestigious than a PhD).

 He taught from 1966 to 1990 at the Lomonosov University and is since 1990 a professor at the University of Minnesota.

 At the beginning of his career (starting from 1963) he, in collaboration with Dynkin, worked on nonlinear stochastic control theory, making advances in the
study of convex, nonlinear partial equations of 2nd order ("i.e." Bellman equations), which were examined with stochastic methods.
</item 2>

<item 3>
New Chronology (Fomenko)
The New Chronology is a pseudohistorical theory which argues that the conventional chronology of Middle Eastern and European history is fundamentally flawed,
and that events attributed to the civilizations of the Roman Empire, Ancient Greece and Ancient Egypt actually occurred during the Middle Ages, more than a
thousand years later.

 The central concepts of the New Chronology are derived from the ideas of Russian scholar Nikolai Morozov (1854–1946), although work by French scholar Jean
Hardouin (1646–1729) can be viewed as an earlier predecessor.

 However, the New Chronology is most commonly associated with Russian mathematician Anatoly Fomenko (born 1945), although published works on the subject are
actually a collaboration between Fomenko and several other mathematicians.

 The concept is most fully explained in "History: Fiction or Science?"

, originally published in Russian.
</item 3>

<item 4>
Alexander Artemev
Alexander Vladimirovich "Sasha" Artemev (Russian: Александр Владимирович "Саша" Артемьев , Belarusian: Аляксандр Уладзіміравіч Арцем'еў ; born August 29, 1985)
is a retired American artistic gymnast.

 Artemev was a member of the bronze medal-winning U.S. team at the 2008 Olympic Games.

 He is the 2006 all-around U.S. national champion.

 Known for his ability on pommel horse, he is the 2007 and 2008 U.S. national champion on the pommel horse and won the bronze medal on the event at the 2006
World Championships.
</item 4>

<item 5>
Gorgias Press
Gorgias Press is an academic publisher of books and journals covering a range of religious and language studies that include Syriac language, Eastern
Christianity, Ancient Near East, Arabic and Islam, Early Christianity, Judaism, and more.

 Gorgias Press was founded in 2001 by George Kiraz, and is based in Piscataway, New Jersey.

 Authors include Sebastian Brock, Clinton Bennett, David C. Parker, Andrei Orlov, Iain Torrance, Philip Khuri Hitti, George Percy Badger, Ignatius Zakka I Iwas,
Ignatius Afram I Barsoum, Ignatius Elias III, Carl Brockelmann, Aziz Suryal Atiya, and William Hatch.
</item 5>

<item 6>
Nicolai V. Krylov
Bellman equations), which were examined with stochastic methods.

 This led to the Evans-Krylov theory, for which he received with Lawrence C. Evans in 2004 the Leroy P. Steele Prize of the American Mathematical Society (for
work done simultaneously and independently by both Krylov and Evans).

 They proved the second order differentiability (Hölder continuity of the second derivative) of the solutions of convex, completely nonlinear, second order
elliptical partial differential equations and thus the existence of "classical solutions" (Theorem of Evans-Krylov).

 He was in 1978 at Helsinki and in 1986 at Berkeley an Invited Speaker for the ICM.

 He received the Humboldt Research Award in 2001.

 In 1993 he was elected a member of the American Academy of Arts and Sciences (1993).

 He should not be confused with the mathematician Nikolay M. Krylov.
</item 6>

<item 7>
The entries profile Russian and Soviet figures across science, arts, politics, and activism: entomologist and prolific author Pavel Marikovsky; film director
Aleksandr Ivanovsky; animator Vladimir Danilevich; actors and collectors Ekaterina and Vladimir Semenikhin; and actor Aleksei Petrenko. They also describe the
anti-tsarist Petrashevsky Circle and member Nikolay Speshnev, plus Marxist revolutionaries, thinkers, and officials including Bazarov, Bag
</item 7>

<item 8>
AES+F
AES+F is an artist collective of four Russian artists: Tatiana Arzamasova (1955), Lev Evzovich (1958), Evgeny Svyatsky (1957), and Vladimir Fridkes (1956).

 It was first formed as AES Group in 1987 by Arzamasova, Evzovich, and Svyatsky, becoming AES+F when Fridkes joined in 1995.

 The collective works in photography, video, installation, and animation, as well as more traditional media, such as painting, drawing, and sculpture.

 AES+F's early work included performance, installation, painting, and illustration.

 Well known for their monumental video-art installations that Gareth Harris describes as "monumental painting set in motion", AES+F create grand visual
narratives that explore contemporary global values, vices and conflicts.
</item 8>

<item 9>
Semyon Aranovich Gershgorin
Semyon Aronovich Gershgorin (August 24, 1901 – May 30, 1933) was a Soviet (born in Pruzhany, Belarus, Russian Empire) mathematician.

 He began as a student at the Petrograd Technological Institute in 1923, became a Professor in 1930, and was given an appointment at the Leningrad Mechanical
Engineering Institute in the same year.

 His contributions include the Gershgorin circle theorem.
</item 9>

<item 10>
Vladimir Arnold
Vladimir Igorevich Arnold (alternative spelling Arnol'd, Russian: Влади́мир И́горевич Арно́льд , 12 June 1937 – 3 June 2010) was a Soviet and Russian
mathematician.

 While he is best known for the Kolmogorov–Arnold–Moser theorem regarding the stability of integrable systems, he made important contributions in several areas
including dynamical systems theory, catastrophe theory, topology, algebraic geometry, symplectic geometry, differential equations, classical mechanics,
hydrodynamics and singularity theory, including posing the ADE classification problem, since his first main result—the solution of Hilbert's thirteenth problem
in 1957 at the age of 19.
</item 10>

<item 11>
A diverse collection profiles artists, performers, filmmakers, writers, scientists, and political figures across Russian, Soviet, Swedish, Australian, and other
cultures. Topics include AES+F, Lev Yilmaz, Lev Kuleshov’s montage theory, Hermann Brunn’s mathematics, and Russian revolutionaries and activists. Film entries
span silent-era landmarks, Soviet cinema and animation, and Hollywood, featuring figures such as Greta Garbo, Mauritz Stiller, Lois Weber, and Gene Hackman.
</item 11>

<item 12>
Goffman (disambiguation)
Erving Goffman (1922–1982) was a Canadian sociologist
</item 12>

<item 13>
Anna Aglatova
Anna Khachaturovna Aglatova (Russian: Анна Хачатуровна Аглатова ) is a Russian soprano singer who was born in Kislovodsk and by 2004 joined the singing
department of the Gnessin State Musical College.

 Prior to it, she was a recipient of the "Sergei Leiferkus grant" from the Vladimir Spivakov Fund and in 2005 made her first public appearance at the Bolshoi
Theatre.

 Her career there, have not started with ease since her father didn't want her to work for Bolshoi.

 In 2003, she was a recipient of the first prize at the Bella voce International Competition and the same year participated at both the Christmas Festival at
Düsseldorf and the fourteenth annual Chaliapin Season at Mineralnye Vody.

 She also was a participant for "Irina Arkhipova Fund" and was a part of the Novosibirsk Opera and Ballet Theatre.
</item 13>

<item 14>
The entries span Soviet and Russian cinema from silent films to 1990s animation. Aleksandr Ivanovsky directed the silent biopic *The Palace and the Fortress*
(1924), romance *Comedienne* (1923), and historical drama *The Decembrists* (1927), plus operetta film *Silva* (1944) and comedy *Tamer of Tigers* (1955),
Lyudmila Kasatkina’s debut. Other works include the Oscar-n
</item 14>

<item 15>
Lev Kuleshov (1899–1970), Soviet filmmaker and theorist, pioneered Soviet montage, the Kuleshov effect, and creative geography. Hermann Brunn (1862–1939),
German mathematician, contributed to convex geometry and knot theory. Mercury’s 165-km Chaikovskij crater honors composer Pyotr Tchaikovsky; a 1970 Soviet
biopic about him earned two Oscar nominations. Søren Kierkegaard (
</item 15>

<item 16>
Nikolay Mitrofanovich Krylov
Nikolay Mitrofanovich Krylov (Russian: Никола́й Митрофа́нович Крыло́в , Ukrainian: Микола Митрофанович Крилов ) (29 November [O.S. 17 November] 1879 – May 11,
1955) was a Russian and Soviet mathematician known for works on interpolation, non-linear mechanics, and numerical methods for solving equations of mathematical
physics.
</item 16>

<item 17>
Anatoly Fomenko
Anatoly Timofeevich Fomenko (Russian: Анато́лий Тимофе́евич Фоме́нко ) (born 13 March 1945 in Stalino, USSR) is a Soviet and Russian mathematician, professor at
Moscow State University, well known as a topologist, and a member of the Russian Academy of Sciences.

 He is author of a pseudoscientific theory known as New Chronology.

 He is also a member of the Russian Academy of Natural Sciences (1991).
</item 17>

<item 18>
Lev Kuleshov
Lev Vladimirovich Kuleshov (Russian: Лев Влади́мирович Кулешо́в ; 13 January [O.S. 1 January] 1899 – 29 March 1970) was a Russian and Soviet filmmaker and film
theorist, one of the founders of the world's first film school, the Moscow Film School.

 He was given the title People's Artist of the RSFSR in 1969.

 He was intimately involved in development of the style of film making known as Soviet montage, especially it's psychological underpinning, including the use of
editing and the cut to emotionally influence the audience, a principle known as the Kuleshov effect.

 He also developed the theory of creative geography, which is the use of the action around a cut to connect otherwise disparate settings into a cohesive
narrative.
</item 18>

<item 19>
Aleksandr Ivanovsky
Aleksandr Ivanovsky (1881–1968) was a Russian screenwriter and film director who worked during the Soviet era.

 Ivanovsky was awarded the Stalin Prize in 1941, for his work on the 1940 film "Musical Story".

 His 1944 operetta film "Silva" was one of the most popular releases in the Soviet Union that year.
</item 19>

<item 20>
Anatoly Maltsev
Anatoly Ivanovich Maltsev (also: Malcev, Mal'cev; Russian: Анато́лий Ива́нович Ма́льцев; 27 November N.S./14 November O.S. 1909, Moscow Governorate – 7 June
1967, Novosibirsk) was born in Misheronsky, near Moscow, and died in Novosibirsk, USSR.

 He was a mathematician noted for his work on the decidability of various algebraic groups. Malcev algebras (generalisations of Lie algebras) are named after
him.
</item 20>
=== END ITEM id=6c266b0f3aeecf3d ===

=== ITEM id=ae0cbf79fc784fa5 ===
Gold sentences and facts:
Sentence 0: Mac OS X , OS X , and macOS version information Version Codename Darwin version Processor support Application support Kernel Date announced Release date Most recent version Rhapsody Developer Release Grail1Z4 / Titan1U 32 - bit PowerPC 32 - bit PowerPC 32 - bit Unknown August 31 , 1997 DR2 ( May 14 , 1998 ) Mac OS X Server 1.0 Hera Unknown March 16 , 1999 1.2 v3 ( October 27 , 2000 ) Mac OS X Developer Preview Unknown May 11 , 1998 March 16 , 1999 DP4 ( April 5 , 2000 ) Mac OS X Public Beta Kodiak 1.2. 1 Unknown September 13 , 2000 N / A Mac OS X 10.0 Cheetah 1.3. 1 Unknown March 24 , 2001 10.0. 4 ( June 22 , 2001 ) Mac OS X 10.1 Puma 1.4. 1 / 5 July 18 , 2001 September 25 , 2001 10.1. 5 ( June 6 , 2002 ) Mac OS X 10.2 Jaguar 6 32 / 64 - bit PowerPC May 6 , 2002 August 24 , 2002 10.2. 8 ( October 3 , 2003 ) Mac OS X 10.3 Panther 7 32 / 64 - bit PowerPC June 23 , 2003 October 24 , 2003 10.3. 9 ( April 15 , 2005 ) Mac OS X 10.4 Tiger 8 32 / 64 - bit PowerPC and Intel 32 / 64 - bit PowerPC and Intel May 4 , 2004 April 29 , 2005 10.4. 11 ( November 14 , 2007 ) Mac OS X 10.5 Leopard 9 32 / 64 - bit PowerPC and Intel June 26 , 2006 October 26 , 2007 10.5. 8 ( August 5 , 2009 ) Mac OS X 10.6 Snow Leopard 10 32 / 64 - bit Intel 32 / 64 - bit Intel 32 - bit PowerPC 32 / 64 - bit June 9 , 2008 August 28 , 2009 10.6. 8 v1. 1 ( July 25 , 2011 ) Mac OS X 10.7 Lion 11 64 - bit Intel 32 / 64 - bit Intel October 20 , 2010 July 20 , 2011 10.7. 5 ( September 19 , 2012 ) OS X 10.8 Mountain Lion 12 64 - bit February 16 , 2012 July 25 , 2012 10.8. 5 ( 12F45 ) ( October 3 , 2013 ) OS X 10.9 Mavericks 13 June 10 , 2013 October 22 , 2013 10.9. 5 ( 13F1112 ) ( September 18 , 2014 ) OS X 10.10 Yosemite 14 June 2 , 2014 October 16 , 2014 10.10. 5 ( 14F27 ) ( August 13 , 2015 ) OS X 10.11 El Capitan 15 June 8 , 2015 September 30 , 2015 10.11. 6 ( 15G31 ) ( July 18 , 2016 ) macOS 10.12 Sierra 16 June 13 , 2016 September 20 , 2016 10.12. 6 ( 16G29 ) ( July 19 , 2017 ) macOS 10.13 High Sierra 17 June 5 , 2017 September 25 , 2017 10.13. 4 ( 17E199 ) ( March 29 , 2018 )
  Fact 0.0: Rhapsody Developer Release had the codenames Grail1Z4 and Titan1U
  Fact 0.1: Rhapsody Developer Release supported 32-bit PowerPC processors
  Fact 0.2: Rhapsody Developer Release applications were 32-bit PowerPC
  Fact 0.3: Rhapsody Developer Release was announced August 31, 1997
  Fact 0.4: The most recent Rhapsody Developer Release version is DR2 (May 14, 1998)
  Fact 0.5: Mac OS X Server 1.0 had the codename Hera
  Fact 0.6: Mac OS X Server 1.0 was released March 16, 1999
  Fact 0.7: The most recent Mac OS X Server 1.0 version is 1.2v3 (October 27, 2000)
  Fact 0.8: Mac OS X Developer Preview was announced May 11, 1998
  Fact 0.9: The most recent Mac OS X Developer Preview version is DP4 (April 5, 2000)
  Fact 0.10: Mac OS X Public Beta had the codename Kodiak
  Fact 0.11: Mac OS X Public Beta had Darwin version 1.2.1
  Fact 0.12: Mac OS X Public Beta was released September 13, 2000
  Fact 0.13: Mac OS X Public Beta has no most recent version listed (N/A)
  Fact 0.14: Mac OS X 10.0 had the codename Cheetah
  Fact 0.15: Mac OS X 10.0 had Darwin version 1.3.1
  Fact 0.16: Mac OS X 10.0 was released March 24, 2001
  Fact 0.17: The most recent Mac OS X 10.0 version is 10.0.4 (June 22, 2001)
  Fact 0.18: Mac OS X 10.1 had the codename Puma
  Fact 0.19: Mac OS X 10.1 had Darwin version 1.4.1 / 5
  Fact 0.20: Mac OS X 10.1 was announced July 18, 2001
  Fact 0.21: Mac OS X 10.1 was released September 25, 2001
  Fact 0.22: The most recent Mac OS X 10.1 version is 10.1.5 (June 6, 2002)
  Fact 0.23: Mac OS X 10.2 had the codename Jaguar
  Fact 0.24: Mac OS X 10.2 had Darwin version 6
  Fact 0.25: Mac OS X 10.2 supported 32-bit and 64-bit PowerPC processors
  Fact 0.26: Mac OS X 10.2 was announced May 6, 2002
  Fact 0.27: Mac OS X 10.2 was released August 24, 2002
  Fact 0.28: The most recent Mac OS X 10.2 version is 10.2.8 (October 3, 2003)
  Fact 0.29: Mac OS X 10.3 had the codename Panther
  Fact 0.30: Mac OS X 10.3 had Darwin version 7
  Fact 0.31: Mac OS X 10.3 supported 32-bit and 64-bit PowerPC processors
  Fact 0.32: Mac OS X 10.3 was announced June 23, 2003
  Fact 0.33: Mac OS X 10.3 was released October 24, 2003
  Fact 0.34: The most recent Mac OS X 10.3 version is 10.3.9 (April 15, 2005)
  Fact 0.35: Mac OS X 10.4 had the codename Tiger
  Fact 0.36: Mac OS X 10.4 had Darwin version 8
  Fact 0.37: Mac OS X 10.4 supported 32-bit and 64-bit PowerPC and Intel processors
  Fact 0.38: Mac OS X 10.4 was announced May 4, 2004
  Fact 0.39: Mac OS X 10.4 was released April 29, 2005
  Fact 0.40: The most recent Mac OS X 10.4 version is 10.4.11 (November 14, 2007)
  Fact 0.41: Mac OS X 10.5 had the codename Leopard
  Fact 0.42: Mac OS X 10.5 had Darwin version 9
  Fact 0.43: Mac OS X 10.5 supported 32-bit and 64-bit PowerPC and Intel processors
  Fact 0.44: Mac OS X 10.5 was announced June 26, 2006
  Fact 0.45: Mac OS X 10.5 was released October 26, 2007
  Fact 0.46: The most recent Mac OS X 10.5 version is 10.5.8 (August 5, 2009)
  Fact 0.47: Mac OS X 10.6 had the codename Snow Leopard
  Fact 0.48: Mac OS X 10.6 had Darwin version 10
  Fact 0.49: Mac OS X 10.6 supported 32-bit and 64-bit Intel processors
  Fact 0.50: Mac OS X 10.6 supported 32-bit PowerPC processors
  Fact 0.51: Mac OS X 10.6 was announced June 9, 2008
  Fact 0.52: Mac OS X 10.6 was released August 28, 2009
  Fact 0.53: The most recent Mac OS X 10.6 version is 10.6.8 v1.1 (July 25, 2011)
  Fact 0.54: Mac OS X 10.7 had the codename Lion
  Fact 0.55: Mac OS X 10.7 had Darwin version 11
  Fact 0.56: Mac OS X 10.7 supported 64-bit Intel processors
  Fact 0.57: Mac OS X 10.7 was announced October 20, 2010
  Fact 0.58: Mac OS X 10.7 was released July 20, 2011
  Fact 0.59: The most recent Mac OS X 10.7 version is 10.7.5 (September 19, 2012)
  Fact 0.60: OS X 10.8 had the codename Mountain Lion
  Fact 0.61: OS X 10.8 had Darwin version 12
  Fact 0.62: OS X 10.8 supported 64-bit Intel processors
  Fact 0.63: OS X 10.8 was announced February 16, 2012
  Fact 0.64: OS X 10.8 was released July 25, 2012
  Fact 0.65: The most recent OS X 10.8 version is 10.8.5 (12F45) (October 3, 2013)
  Fact 0.66: OS X 10.9 had the codename Mavericks
  Fact 0.67: OS X 10.9 had Darwin version 13
  Fact 0.68: OS X 10.9 was announced June 10, 2013
  Fact 0.69: OS X 10.9 was released October 22, 2013
  Fact 0.70: The most recent OS X 10.9 version is 10.9.5 (13F1112) (September 18, 2014)
  Fact 0.71: OS X 10.10 had the codename Yosemite
  Fact 0.72: OS X 10.10 had Darwin version 14
  Fact 0.73: OS X 10.10 was announced June 2, 2014
  Fact 0.74: OS X 10.10 was released October 16, 2014
  Fact 0.75: The most recent OS X 10.10 version is 10.10.5 (14F27) (August 13, 2015)
  Fact 0.76: OS X 10.11 had the codename El Capitan
  Fact 0.77: OS X 10.11 had Darwin version 15
  Fact 0.78: OS X 10.11 was announced June 8, 2015
  Fact 0.79: OS X 10.11 was released September 30, 2015
  Fact 0.80: The most recent OS X 10.11 version is 10.11.6 (15G31) (July 18, 2016)
  Fact 0.81: macOS 10.12 had the codename Sierra
  Fact 0.82: macOS 10.12 had Darwin version 16
  Fact 0.83: macOS 10.12 was announced June 13, 2016
  Fact 0.84: macOS 10.12 was released September 20, 2016
  Fact 0.85: The most recent macOS 10.12 version is 10.12.6 (16G29) (July 19, 2017)
  Fact 0.86: macOS 10.13 had the codename High Sierra
  Fact 0.87: macOS 10.13 had Darwin version 17
  Fact 0.88: macOS 10.13 was announced June 5, 2017
  Fact 0.89: macOS 10.13 was released September 25, 2017
  Fact 0.90: The most recent macOS 10.13 version is 10.13.4 (17E199) (March 29, 2018)
Sentence 1: macOS Screenshot of the macOS High Sierra desktop Developer Apple , Inc . Written in C++ Objective - C Swift OS family Macintosh , Unix Working state Current Source model Closed source ( with open source components ) Initial release March 24 , 2001 ; 17 years ago ( 2001 - 03 - 24 ) Latest release 10.13. 4 ( 17E202 ) ( April 24 , 2018 ; 2 days ago ( 2018 - 04 - 24 ) ) ( ± ) Latest preview 10.13. 5 beta 2 ( 17B45c ) ( April 17 , 2018 ; 9 days ago ( 2018 - 04 - 17 ) ) ( ± ) Marketing target Personal computing Available in 34 languages List of languages As of macOS Sierra : Arabic , Catalan , Croatian , Chinese ( Simplified ) , Chinese ( Traditional ) , Czech , Danish , Dutch , English , Finnish , French , German , Greek , Hebrew , Hungarian , Indonesian , Italian , Japanese , Korean , Malay , Norwegian , Polish , Portuguese ( Brazil ) , Portuguese ( Portugal ) , Romanian , Russian , Slovak , Spanish ( Mexico ) , Spanish ( Spain ) , Swedish , Thai , Turkish , Ukrainian , Vietnamese Update method Mac App Store ( 10.8 + ) Software Update ( 10.0 -- 10.7 ) Platforms x86 - 64 ( 10.4. 7 - present ) IA - 32 ( 10.4. 4 -- 10.6. 8 ; discontinued ) PowerPC ( 10.0 -- 10.5. 8 ; discontinued ) Kernel type Hybrid ( XNU ) Default user interface Graphical ( Aqua ) License Commercial software , proprietary software Preceded by Classic Mac OS Official website www.apple.com/macos Support status Supported
  Fact 1.0: macOS infobox: developer is Apple Inc.
  Fact 1.1: macOS is written in C++, Objective-C, and Swift
  Fact 1.2: macOS belongs to the Macintosh and Unix OS family
  Fact 1.3: macOS is a current working system
  Fact 1.4: macOS is closed source, with open source components
  Fact 1.5: macOS initial release was March 24, 2001
  Fact 1.6: Latest macOS release is 10.13.4 (17E202), April 24, 2018
  Fact 1.7: Latest macOS preview is 10.13.5 beta 2 (17B45c), April 17, 2018
  Fact 1.8: macOS marketing target is personal computing
  Fact 1.9: As of macOS Sierra, macOS is available in 34 languages: Arabic, Catalan, Croatian, Chinese (Simplified), Chinese (Traditional), Czech, Danish, Dutch, English, Finnish, French, German, Greek, Hebrew, Hungarian, Indonesian, Italian, Japanese, Korean, Malay, Norwegian, Polish, Portuguese (Brazil), Portuguese (Portugal), Romanian, Russian, Slovak, Spanish (Mexico), Spanish (Spain), Swedish, Thai, Turkish, Ukrainian, and Vietnamese
  Fact 1.10: macOS is updated through the Mac App Store for 10.8 and later
  Fact 1.11: macOS 10.0 to 10.7 were updated through Software Update
  Fact 1.12: macOS runs on x86-64 from 10.4.7 to present
  Fact 1.13: macOS ran on IA-32 from 10.4.4 to 10.6.8, now discontinued
  Fact 1.14: macOS ran on PowerPC from 10.0 to 10.5.8, now discontinued
  Fact 1.15: macOS kernel type is hybrid (XNU)
  Fact 1.16: macOS default user interface is graphical (Aqua)
  Fact 1.17: macOS license is commercial and proprietary software
  Fact 1.18: macOS is preceded by Classic Mac OS
  Fact 1.19: macOS official website is www.apple.com/macos
  Fact 1.20: macOS support status is supported
Sentence 2: macOS is the second major series of Macintosh operating systems . The first is colloquially called the `` classic '' Mac OS , which was introduced in 1984 , and the final release of which was Mac OS 9 in 1999 . The first desktop version , Mac OS X 10.0 , was released in March 2001 , with its first update , 10.1 , arriving later that year . After this , Apple began naming its releases after big cats , which lasted until OS X 10.8 Mountain Lion . Since OS X 10.9 Mavericks , releases have been named after landmarks in California . Apple shortened the name to `` OS X '' in 2012 and then changed it to `` macOS '' in 2016 , adopting the nomenclature that it uses for their other operating systems , iOS , watchOS , and tvOS . The latest version is macOS High Sierra , which was publicly released in September 2017 .
  Fact 2.0: macOS is the second major series of Macintosh operating systems
  Fact 2.1: The first series is colloquially called the classic Mac OS
  Fact 2.2: Classic Mac OS was introduced in 1984
  Fact 2.3: The final classic Mac OS release was Mac OS 9 in 1999
  Fact 2.4: The first desktop version of macOS was Mac OS X 10.0, released in March 2001
  Fact 2.5: Mac OS X 10.1 was the first update, arriving later in 2001
  Fact 2.6: After this, Apple named its releases after big cats, until OS X 10.8 Mountain Lion
  Fact 2.7: Since OS X 10.9 Mavericks, releases have been named after landmarks in California
  Fact 2.8: Apple shortened the name to OS X in 2012
  Fact 2.9: Apple changed the name to macOS in 2016
  Fact 2.10: The name change adopted the nomenclature Apple uses for iOS, watchOS, and tvOS
  Fact 2.11: The latest version is macOS High Sierra
  Fact 2.12: macOS High Sierra was publicly released in September 2017

Retrieved items:
<item 1>
macOS
MacOS - Wikipedia MacOS Jump to : navigation , search This article is about the current Apple operating system for Mac computers . For pre-2001 versions , see
Classic Mac OS . `` OSX '' and `` OS X '' redirect here . For other uses , see OSX ( disambiguation ) . macOS Screenshot of the macOS High Sierra desktop
Developer Apple , Inc . Written in C++ Objective - C Swift OS family Macintosh , Unix Working state Current Source model Closed source ( with open source
components ) Initial release March 24 , 2001 ; 17 years ago ( 2001 - 03 - 24 ) Latest release 10.13. 4 ( 17E202 ) ( April 24 , 2018 ; 2 days ago ( 2018 - 04 -
24 ) ) ( ± ) Latest preview 10.13.
</item 1>

<item 2>
macOS
IDG Consumer & SMB , Inc . ISBN 9781937821388 . Jump up ^ Davis , Jim ( May 11 , 1998 ) . `` OS X is the future for Apple '' . CNET . Retrieved July 17 , 2013 .
Jump up ^ Steven Borden - Weill ( April 15 , 2011 ) . `` Kodiak to Lion : 10 years of Mac OS X '' . Network World . Jump up ^ `` Apple Previews Next Version of
Mac OS X '' ( Press release ) . Apple . July 18 , 2001 . Retrieved January 2 , 2018 . Jump up ^ `` Apple Previews `` Jaguar '' , the Next Major Release of Mac
OS X '' ( Press release ) . Apple . May 6 , 2002 . Retrieved January 2 , 2018 . Jump up ^ `` Apple Previews Mac OS X `` Panther '' '' ( Press release ) . Apple
. June 23 , 2003 . Retrieved January 2 , 2018 .
</item 2>

<item 3>
macOS
8 ; discontinued ) PowerPC ( 10.0 -- 10.5. 8 ; discontinued ) Kernel type Hybrid ( XNU ) Default user interface Graphical ( Aqua ) License Commercial software ,
proprietary software Preceded by Classic Mac OS Official website www.apple.com/macos Support status Supported macOS ( / ˌmækoʊˈɛs / ; previously Mac OS X , then
OS X ) is a series of graphical operating systems developed and marketed by Apple Inc. since 2001 . It is the primary operating system for Apple 's Mac family
of computers . Within the market of desktop , laptop and home computers , and by web usage , it is the second most widely used desktop OS , after Microsoft
Windows . macOS is the second major series of Macintosh operating systems . The first is colloquially called the `` classic '' Mac OS , which was introduced in
1984 , and the final release of which was Mac OS 9 in 1999 . The first desktop version , Mac OS X 10.0 , was released in March 2001 , with its first update ,
10.1 , arriving later that year .
</item 3>

<item 4>
macOS
. Apple . July 15 , 2004 . Retrieved December 20 , 2006 . The current version of Mac OS is Mac OS X ( pronounced `` Mac O-S ten '' ) . Jump up ^ Siracusa , John
( March 24 , 2006 ) . `` Five years of Mac OS X '' . Ars Technica . Condé Nast Digital . Retrieved April 15 , 2009 . Even Steve Jobs still says `` ecks ''
instead of `` ten '' sometimes . Jump up ^ Kelly , Spencer ( February 26 , 2011 ) . Click - BBC TV programme . BBC . Retrieved March 20 , 2011 . Of course X /
ɛks / does mean 10 , but anyone who used to poke around on Unix systems will know that in those days anything Unix had an X ( ˈɛks ) in it , and OS Ten is
written OS X ( ˈɛks ) in honour of the fact that it is based on UNIX , unlike its predecessors .
</item 4>

<item 5>
macOS
After this , Apple began naming its releases after big cats , which lasted until OS X 10.8 Mountain Lion . Since OS X 10.9 Mavericks , releases have been named
after landmarks in California . Apple shortened the name to `` OS X '' in 2012 and then changed it to `` macOS '' in 2016 , adopting the nomenclature that it
uses for their other operating systems , iOS , watchOS , and tvOS . The latest version is macOS High Sierra , which was publicly released in September 2017 .
Between 1999 and 2009 , Apple sold a separate series of operating systems called Mac OS X Server . The initial version , Mac OS X Server 1.0 , was released in
1999 with a user interface similar to Mac OS 8.5 . After this , new versions were introduced concurrently with the desktop version of Mac OS X . Beginning with
Mac OS X 10.7 Lion , the server functions were made available as a separate package on the Mac App Store . macOS is based on technologies developed between 1985
and 1997 at NeXT , a company that Apple co-founder Steve Jobs created after leaving the company .
</item 5>

<item 6>
macOS
Left to right : Cheetah / Puma ( 1 ) , Jaguar ( 2 ) , Panther ( 3 ) , Tiger ( 4 ) , Leopard ( 5 ) , Snow Leopard ( 6 ) , Lion ( 7 ) , Mountain Lion ( 8 ) ,
Mavericks ( 9 ) , Yosemite ( 10 ) , El Capitan ( 11 ) , Sierra ( 12 ) High Sierra ( 13 ) . Mac OS X , OS X , and macOS version information Version Codename
Darwin version Processor support Application support Kernel Date announced Release date Most recent version Rhapsody Developer Release Grail1Z4 / Titan1U 32 -
bit PowerPC 32 - bit PowerPC 32 - bit Unknown August 31 , 1997 DR2 ( May 14 , 1998 ) Mac OS X Server 1.0 Hera Unknown March 16 , 1999 1.2 v3 ( October 27 , 2000
) Mac OS X Developer Preview Unknown May 11 , 1998 March 16 , 1999 DP4 ( April 5 , 2000 ) Mac OS X Public Beta Kodiak 1.2.
</item 6>

<item 7>
macOS
archive.arstechnica.com . Retrieved 2017 - 04 - 29 . Jump up ^ Williams , Justin ( 2008 - 03 - 11 ) . Getting StartED with Mac OS X Leopard . Apress . ISBN
9781430205197 . Jump up ^ `` Apple Cease - And - Desists Stupidity Leak '' . Slashdot. 2001 . Retrieved November 5 , 2008 . Jump up ^ `` Apple Makes Mac OS X
the Default Operating System on All Macs '' ( Press release ) . Apple . January 7 , 2002 . Retrieved January 2 , 2018 . Jump up ^ `` Jaguar `` Unleashed '' at
10 : 20 pm Tonight '' ( Press release ) . Apple . August 23 , 2002 . Retrieved January 2 , 2018 . Jump up ^ The headline of the press release mention `` Jaguar
'' , while the codename was not mentioned for earlier versions . See Apple 's `` Jaguar '' press release , compared to their Mac OS X v10.
</item 7>

<item 8>
macOS
With increasing popularity of the internet , Apple offered additional online services , including the . Mac , MobileMe and most recently iCloud products . It
later began selling third - party applications through the Mac App Store . Newer versions of Mac OS X also included modifications to the general interface ,
moving away from the striped gloss and transparency of the initial versions . Some applications began to use a brushed metal appearance , or non-pinstriped
titlebar appearance in version 10.4 . In Leopard , Apple announced a unification of the interface , with a standardized gray - gradient window style . In 2006 ,
the first Intel Macs released used a specialized version of Mac OS X 10.4 Tiger . A key development for the system was the announcement and release of the
iPhone from 2007 onwards . While Apple 's previous iPod media players used a minimal operating system , the iPhone used an operating system based on Mac OS X ,
which would later be called `` iPhone OS '' and then iOS . The simultaneous release of two operating systems based on the same frameworks placed tension on
Apple , which cited the iPhone as forcing it to delay Mac OS X 10.5 Leopard .
</item 8>

<item 9>
macOS
January 21 , 2009 . Retrieved January 29 , 2009 . Jump up ^ `` XProtect Explained : How Your Mac 's Built - in Anti-malware Software Works '' . How - To Geek .
May 18 , 2015 . Jump up ^ Nudd , Tim . `` Apple 's Get a Mac campaign '' . AdWeek . Retrieved 2 December 2015 . Jump up ^ Arthur , Charles . `` Apple tweaks
Microsoft over Vista ad spending '' . The Guardian . Retrieved 2 December 2015 . External links macOS -- official site macOS History Architecture Components
Technologies Server Software Versions Server 1.0 Hera Public Beta Kodiak 10.0 Cheetah 10.1 Puma 10.2 Jaguar 10.3 Panther 10.4 Tiger 10.5 Leopard 10.6 Snow
Leopard 10.7 Lion 10.8 Mountain Lion 10.9 Mavericks 10.10 Yosemite 10.11 El Capitan 10.12 Sierra 10.13 High Sierra Applications Automator Calculator Calendar
Chess Contacts Dashboard Dictionary DVD Player FaceTime Finder Game Center Grapher iTunes ( version history )
</item 9>

<item 10>
macOS
Throughout the early 1990s , Apple had tried to create a `` next - generation '' OS to succeed its classic Mac OS through the Taligent , Copland and Gershwin
projects , but all of them were eventually abandoned . This led Apple to purchase NeXT in 1996 , allowing NeXTSTEP , then called OPENSTEP , to serve as the
basis for Apple 's next generation operating system . This purchase also led to Steve Jobs returning to Apple as an interim , and then the permanent CEO ,
shepherding the transformation of the programmer - friendly OPENSTEP into a system that would be adopted by Apple 's primary market of home users and creative
professionals . The project was first code named `` Rhapsody '' and then officially named Mac OS X . Mac OS X Launch of Mac OS X Mac OS X was originally
presented as the tenth major version of Apple 's operating system for Macintosh computers ; current versions of macOS retain the major version number `` 10 '' .
Previous Macintosh operating systems ( versions of the classic Mac OS ) were named using Arabic numerals , as with Mac OS 8 and Mac OS 9 .
</item 10>
=== END ITEM id=ae0cbf79fc784fa5 ===

=== ITEM id=bd75f03f26754730 ===
Gold sentences and facts:
Sentence 0: John Brown 's raid on Harper 's Ferry ( also known as John Brown 's raid or The raid on Harper 's Ferry ) was an effort by armed abolitionist John Brown to initiate an armed slave revolt in 1859 by taking over a United States arsenal at Harpers Ferry , Virginia . Brown 's party of 22 was defeated by a company of U.S. Marines , led by First Lieutenant Israel Greene . Colonel Robert E. Lee was in overall command of the operation to retake the arsenal . John Brown had originally asked Harriet Tubman and Frederick Douglass , both of whom he had met in his transformative years as an abolitionist in Springfield , Massachusetts , to join him in his raid , but Tubman was prevented by illness and Douglass declined , as he believed Brown 's plan would fail .
  Fact 0.0: John Brown's raid on Harper's Ferry is also known as John Brown's raid.
  Fact 0.1: John Brown's raid on Harper's Ferry is also known as The raid on Harper's Ferry.
  Fact 0.2: John Brown's raid on Harper's Ferry was an effort by armed abolitionist John Brown to initiate an armed slave revolt in 1859.
  Fact 0.3: The raid aimed to start the armed slave revolt by taking over a United States arsenal at Harpers Ferry, Virginia.
  Fact 0.4: Brown's party of 22 was defeated by a company of U.S. Marines.
  Fact 0.5: The company of U.S. Marines that defeated Brown's party was led by First Lieutenant Israel Greene.
  Fact 0.6: Colonel Robert E. Lee was in overall command of the operation to retake the arsenal.
  Fact 0.7: John Brown had originally asked Harriet Tubman to join him in the raid.
  Fact 0.8: John Brown had originally asked Frederick Douglass to join him in the raid.
  Fact 0.9: John Brown had met Harriet Tubman and Frederick Douglass during his transformative years as an abolitionist in Springfield, Massachusetts.
  Fact 0.10: Harriet Tubman was prevented from joining the raid by illness.
  Fact 0.11: Frederick Douglass declined to join the raid.
  Fact 0.12: Frederick Douglass believed Brown's plan would fail.
Sentence 1: By 3 : 30 that afternoon , President James Buchanan ordered a company of U.S. Marines ( the only government troops in the immediate area ) to march on Harpers Ferry under the command of Brevet Colonel Robert E. Lee , lieutenant colonel of the 2nd U.S. Cavalry Regiment. Lee had been on leave from his regiment , stationed in Texas , when he was hastily called to lead the detachment and had to command it while wearing his civilian clothes .
  Fact 1.0: By 3:30 that afternoon, President James Buchanan ordered a company of U.S. Marines to march on Harpers Ferry.
  Fact 1.1: The Marines were the only government troops in the immediate area.
  Fact 1.2: The Marines marched on Harpers Ferry under the command of Brevet Colonel Robert E. Lee.
  Fact 1.3: Robert E. Lee was lieutenant colonel of the 2nd U.S. Cavalry Regiment.
  Fact 1.4: Lee had been on leave from his regiment when he was hastily called to lead the detachment.
  Fact 1.5: Lee's regiment was stationed in Texas.
  Fact 1.6: Lee had to command the detachment while wearing his civilian clothes.

Retrieved items:
<item 1>
John Brown's raid on Harpers Ferry
John Brown 's Raid on Harpers Ferry : A Brief History with Documents ( 2008 ) excerpt and text search Field , Ron . Avenging Angel ; John Brown 's Raid on
Harpers Ferry 1859 ( 2012 ) . Osprey Raid Series # 36 . Osprey Publishing . ISBN 9781849087575 Fraser , George MacDonald . Flashman and the Angel of the Lord (
1994 ) Lee , Robert E. `` Col. Robert E. Lee 's Report Concerning the Attack at Harper 's Ferry , October 19 , 1859 '' online Horwitz , Tony . Midnight Rising :
John Brown and the Raid That Sparked the Civil War ( 2011 ) Henry Holt and Company Mason , J.M. `` Senate Select Committee Report on the Harper 's Ferry
Invasion , June 15 , 1860 '' online Nalty , Bernard C. The United States Marines at Harpers Ferry and in the Civil War ( 1959 ) History & Museums Division ,
United States Marine Corps . online National Park Service History Series .
</item 1>

<item 2>
John Brown's raid on Harpers Ferry
Marines : 1 killed 1 wounded Virginia and Maryland Militia : Unknown 10 killed 7 captured 5 escaped Civilians : 6 killed 9 wounded John Brown 's raid on Harper
's Ferry ( also known as John Brown 's raid or The raid on Harper 's Ferry ) was an effort by armed abolitionist John Brown to initiate an armed slave revolt in
1859 by taking over a United States arsenal at Harpers Ferry , Virginia . Brown 's party of 22 was defeated by a company of U.S. Marines , led by First
Lieutenant Israel Greene . Colonel Robert E. Lee was in overall command of the operation to retake the arsenal . John Brown had originally asked Harriet Tubman
and Frederick Douglass , both of whom he had met in his transformative years as an abolitionist in Springfield , Massachusetts , to join him in his raid , but
Tubman was prevented by illness and Douglass declined , as he believed Brown 's plan would fail .
</item 2>

<item 3>
John Brown's raid on Harpers Ferry
Contents ( hide ) 1 Brown 's preparation 2 Advance knowledge of raid 3 The raid 3.1 October 16 3.2 October 17 3.3 October 18 3.4 October 19 4 Aftermath 5
Casualties 5.1 John Brown 's raiders 5.2 Others 6 Liberated slaves 7 See also 8 Notes 8.1 Citations 8.2 Bibliography 9 External links Brown 's preparation (
edit ) John Brown rented the Kennedy Farmhouse , with a small cabin nearby , 4 miles ( 6.4 km ) north of Harpers Ferry near the community of Dargan in
Washington County , Maryland , and took up residence under the name Isaac Smith . Brown came with a small group of men minimally trained for military action .
His group included 18 men besides himself ( 13 white men , 5 black men ) . Northern abolitionist groups sent 198 breech - loading . 52 caliber Sharps carbines (
`` Beecher 's Bibles '' ) and 950 pikes ( obtained in late September from Charles Blair of Collinsville Axe Co.
</item 3>

<item 4>
John Brown's raid on Harpers Ferry
The Kennedy Farmhouse served as `` barracks , arsenal , supply depot , mess hall , debate club , and home '' . It was very crowded and life there was tedious .
Brown was worried about arousing neighbors ' suspicions . As a result , the raiders had to stay indoors during the daytime , without much to do but study ,
drill , argue politics , discuss religion , and play cards and checkers . Brown 's daughter - in - law Martha served as cook and housekeeper . His daughter
Annie served as lookout . Brown wanted women at the farm , to prevent suspicions of a large all - male group . The raiders went outside at night to drill and
get fresh air . Thunderstorms were welcome since they concealed noise from Brown 's neighbors . Brown did not plan to have a sudden raid and escape to the
mountains . Rather , he intended to use those rifles and pikes he captured at the arsenal , in addition to those he brought along , to arm rebellious slaves
with the aim of striking terror in the slaveholders in Virginia . He believed that on the first night of action , 200 - 500 black slaves would join his line .
</item 4>

<item 5>
John Brown's raid on Harpers Ferry
Regardless , one was killed trying to escape across the Potomac River , the other was wounded and later died in the Charles Town jail . ) 9 other civilians were
wounded . Marines Private Luke Quinn ( Killed during the storming of the engine house . ) Buried in Harpers Ferry Catholic Cemetery on Rte. 340 . Private
Matthew Ruppert ( Shot in the face during the storming of the engine house ; survived . ) Liberated slaves ( edit ) Mayor Beckham 's Will Book called for the
liberation of Isaac Gilbert , his wife , and three children upon his death . When Edwin Coppock killed Beckham the five slaves were free . See also ( edit )
List of incidents of civil unrest in the United States Notes ( edit ) Citations ( edit ) ^ Jump up to : `` John Brown 's raid on Harpers Ferry '' . History.com
. Retrieved 1 May 2015 . Jump up ^ In many books the town is called `` Harper 's Ferry . '' For example , `` Col.
</item 5>

<item 6>
John Brown's raid on Harpers Ferry
During the day , four townspeople were killed , including the mayor . Realizing his escape was cut , Brown took nine of his captives and moved into the smaller
engine house , which would come to be known as John Brown 's Fort . The raiders blocked entry of the windows and doors and traded sporadic gunfire with
surrounding forces . At one point Brown sent out his son , Watson , and Aaron Dwight Stevens with a white flag , but Watson was mortally wounded and Stevens was
shot and captured . The raid was rapidly failing . One of Brown 's men , William H. Leeman , panicked and made an attempt to flee by swimming across the Potomac
River , but he was shot and fatally injured while doing so . During the intermittent shooting , Brown 's other son , Oliver , was also hit ; he died after a
brief period . At around 3 : 00 p.m. a militia company led by Captain E.G. Alburtis arrived by train from Martinsburg , Virginia . Most of the militia members
were Baltimore & Ohio Railroad employees . The militia forced the raiders inside the engine house .
</item 6>

<item 7>
John Brown's raid on Harpers Ferry
2007 On Sunday night , October 16 , 1859 , Brown left four of his men behind as a rear - guard : his son , Owen Brown , Barclay Coppock , and Frank Meriam ; he
led the rest into the town of Harpers Ferry , Virginia . Brown detached a party under John Cook Jr. to capture Colonel Lewis Washington , great - grandnephew of
George Washington , at his nearby Beall - Air estate , some of his slaves , and two relics of George Washington : a sword allegedly presented to Washington by
Frederick the Great and two pistols given by Marquis de Lafayette , which Brown considered talismans . The party carried out its mission and returned via the
Allstadt House , where they took more hostages . Brown 's main party captured several watchmen and townspeople in Harpers Ferry . Brown 's men needed to capture
the weapons and escape before word could be sent to Washington . The raid was going well for Brown 's men . They cut the telegraph wire and seized a Baltimore &
Ohio train passing through . A free black man was the first casualty of the raid .
</item 7>

<item 8>
John Brown's raid on Harpers Ferry
A free black man was the first casualty of the raid . Hayward Shepherd , an African - American baggage handler on the train , confronted the raiders ; they shot
and killed him . For some reason , Brown let the train continue , and the conductor alerted the authorities down the line . Brown had been sure that he would
win the support of local slaves in joining the rebellion , but a massive uprising did not occur , because word had not been spread about the uprising , so the
slaves nearby did not know about it . Although the white townspeople soon began to fight back against the raiders , Brown 's men succeeded in capturing the
armory that evening . October 17 ( edit ) Army workers discovered Brown 's men early on the morning of October 17 . Local militia , farmers and shopkeepers
surrounded the armory . When a company of militia captured the bridge across the Potomac River , any route of escape for the raiders was cut off . During the
day , four townspeople were killed , including the mayor .
</item 8>

<item 9>
Militia forced John Brown’s raiders into Harpers Ferry’s engine house, freed over two dozen prisoners, and suffered eight wounded. President Buchanan ordered
U.S. Marines there under Robert E. Lee, who had been recalled from leave in civilian clothes. On October 18, after local militia commanders declined to attack,
Lee sent J.E.B. Stuart to offer surrender; Brown refused. Lt. Israel Greene led Marines in an assault, using a ladder as a battering ram to breach the
</item 9>

<item 10>
On October 16, 1859, John Brown led raiders into Harpers Ferry, Virginia, aiming to seize weapons and escape before authorities could respond. They captured
Colonel Lewis Washington, hostages, and George Washington’s relics, cut telegraph lines, and stopped a B&O train; a free Black man was the raid’s first
casualty. Marines soon stormed the raiders’ position. Brown was struck with a saber and wounded, and within minutes the surviving raiders were captured.
</item 10>

<item 11>
In 1859, abolitionist John Brown led 22 men in a raid on the Harpers Ferry arsenal, hoping to spark a slave revolt and seize its estimated 100,000 weapons. U.S.
Marines, led by Lt. Israel Greene under Col. Robert E. Lee, defeated the raiders. Harriet Tubman could not join because of illness; Frederick Douglass refused,
predicting failure, while Shields Green joined. Reported losses included one Marine killed and one wounded, six civilians killed
</item 11>

<item 12>
John Brown's raid on Harpers Ferry
p. 162 . ISBN 978 - 0195304510 . Jump up ^ Greeley , Horace ( 1864 ) . The American Conflict : A History : Part One . p. 292 . ISBN 9781417908288 . Jump up ^
National Park Service History Series . John Brown 's Raid ( 2009 ) , pp. 49 -- 50 Jump up ^ Emory M. Thomas , Robert E. Lee : A Biography ( 1995 ) pp. 180 Jump
up ^ Israel Green , Eyewitness Account , University of Virginia Jump up ^ Col. Robert E. Lee , Report to the Adjutant General Concerning the Attack at Harper 's
Ferry , University of Missouri Kansas City , Law School Jump up ^ Simmons , William J. , and Henry McNeal Turner . Men of Mark : Eminent , Progressive and
Rising . GM Rowell & Company , 1887 . p. 160 Jump up ^ Oates 1984 , p. 351 Jump up ^ Horowitz 2011 , p. 212 Jump up ^ James M. McPherson . Battle Cry of Freedom
.
</item 12>

<item 13>
John Brown's raid on Harpers Ferry
The militia forced the raiders inside the engine house . They broke into the guardroom and freed over two dozen prisoners . Eight militiamen were wounded .
Alburtis said that he could have ended the raid with help from other citizens . By 3 : 30 that afternoon , President James Buchanan ordered a company of U.S.
Marines ( the only government troops in the immediate area ) to march on Harpers Ferry under the command of Brevet Colonel Robert E. Lee , lieutenant colonel of
the 2nd U.S. Cavalry Regiment. Lee had been on leave from his regiment , stationed in Texas , when he was hastily called to lead the detachment and had to
command it while wearing his civilian clothes . October 18 ( edit ) This section needs additional citations for verification . Please help improve this article
by adding citations to reliable sources . Unsourced material may be challenged and removed . ( October 2017 ) ( Learn how and when to remove this template
message ) Lee first offered the role of attacking the engine house to the local militia units on the spot . Both militia commanders declined , and Lee turned to
the Marines .
</item 13>

<item 14>
John Brown's raid on Harpers Ferry
For example , `` Col. Robert E. Lee 's Report Concerning the Attack at Harper 's Ferry , October 19 , 1859 , '' ; Horace Greeley , The American Conflict : A
History of the Great Rebellion in the United States of America , 1860 -- 64 . Volume : 1 . ( 1866 ) , p. 279 ; French Ensor Chadwick , Causes of the Civil War ,
1859 -- 1861 ( 1906 ) p. 74 ; Allan Nevins , The Emergence of Lincoln ( 1950 ) vol 2 ch 3 ; James M. McPherson , Battle Cry of Freedom : The Civil War Era (
1988 ) , p. 201 ; Stephen W. Sears , Landscape Turned Red : The Battle of Antietam ( 2003 ) p. 116 . Jump up ^ Hoffman , Colonel Jon T. , USMC : A Complete
History , Marine Corps Association , Quantico , Virginia , ( 2002 ) , p. 84 . Jump up ^ Taylor , Marian ( 2004 ) .
</item 14>

<item 15>
John Brown's raid on Harpers Ferry
, Collinsville , CT ) , in preparation for the raid . The United States Armory was a huge complex of buildings that manufactured small arms for the U.S. Army (
1801 -- 1861 ) , with an Arsenal ( storehouse ) that was thought to contain 100,000 muskets and rifles at the time . An illustration of Brown trying to persuade
abolitionist Frederick Douglass to join him in the raid on Harpers Ferry . Douglass refused . Brown attempted to attract more black recruits . He tried
recruiting Frederick Douglass as a liaison officer to the slaves in a meeting held in a quarry at Chambersburg , Pa . It was at this meeting that ex-slave ``
Emperor '' Shields Green consented to join with John Brown on his attack on the United States Armory , Green stating to Douglass `` I believe I will go with the
old man '' . Douglass declined , indicating to Brown that he believed the raid was a suicide mission . The plan was `` an attack on the federal government ''
that `` would array the whole country against us ... You will never get out alive '' , he warned .
</item 15>

<item 16>
John Brown's raid on Harpers Ferry
October 19 ( edit ) Robert E. Lee made a synopsis of the events that took place at Harpers Ferry . According to Lee 's notes , Lee believed John Brown was a
madman , `` ... the plan ( raiding the Harpers Ferry Arsenal ) was the attempt of a fanatic or madman . '' Lee also believed that the blacks in the raid were
forced by Brown . `` The blacks , whom he ( John Brown ) forced from their homes in this neighborhood , as far as I could learn , gave him no voluntary
assistance . '' Lee attributed John Brown 's `` temporary success '' by creating panic and confusion and by `` magnifying '' the number of participants involved
in the raid . Aftermath ( edit ) See also : Virginia v. John Brown A contemporary newspaper illustration showing the interior of the engine house immediately
before the door is broken down by U.S. Marines John Brown wrote his last prophecy on December 2 of 1859 . Colonel Lee and John Stuart searched the surrounding
country for fugitives who had participated in the attack .
</item 16>

<item 17>
John Brown, an abolitionist, prepared at Maryland’s Kennedy Farm under an alias, recruiting a small, minimally trained interracial force and collecting Sharps
carbines and pikes. Despite warnings to officials and supporters, he led 22 men into Harpers Ferry on October 16, 1859, hoping to seize weapons, spark an
enslaved people’s uprising, and lead a campaign south. The uprising failed; Marines under Robert E. Lee stormed the raiders’ barricade, killing or capturing
</item 17>

<item 18>
John Brown prepared for his Harpers Ferry raid from the Kennedy Farmhouse in Maryland, using the alias Isaac Smith. His small, minimally trained force included
18 men besides Brown—13 white and five Black. Northern abolitionists supplied 198 .52-caliber Sharps carbines, known as “Beecher’s Bibles,” and 950 pikes.
</item 18>

<item 19>
John Brown’s raid on Harpers Ferry took place October 16–18, 1859, in (West) Virginia. Brown led a group of white and Black abolitionist insurgents in an
attempt to seize the federal arsenal. U.S. forces, including 88 Marines commanded by Robert E. Lee, with Israel Greene and Jeb Stuart also listed as commanders,
defeated the raiders. The excerpt gives no casualty figures.
</item 19>

<item 20>
John Brown's raid on Harpers Ferry
John Brown 's raid on Harpers Ferry - wikipedia John Brown 's raid on Harpers Ferry Jump to : navigation , search John Brown 's Raid on Harper 's Ferry Part of
pre-Civil War conflicts Harper 's Weekly illustration of U.S. Marines attacking John Brown 's `` Fort '' Date October 16 -- 18 , 1859 Location Harpers Ferry , (
West ) Virginia Result U.S. victory Belligerents United States Abolitionist Insurgents Commanders and leaders Robert E. Lee Israel Greene Jeb Stuart John Brown
Strength 88 U.S. Marines Unknown number of Virginia Militia and Maryland Militia 8 white men 12 free black men 1 freed slave 1 fugitive slave Casualties and
losses U.S.
</item 20>
=== END ITEM id=bd75f03f26754730 ===
