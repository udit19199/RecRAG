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

=== ITEM id=91a3af3225ee2b42 ===
Gold sentences and facts:
Sentence 0: Nikolay Mitrofanovich Krylov (Russian: Никола́й Митрофа́нович Крыло́в , Ukrainian: Микола Митрофанович Крилов ) (29 November [O.S. 17 November] 1879 – May 11, 1955) was a Russian and Soviet mathematician known for works on interpolation, non-linear mechanics, and numerical methods for solving equations of mathematical physics.
  Fact 0.0: Nikolay Mitrofanovich Krylov was born on 29 November [O.S. 17 November] 1879.
  Fact 0.1: Nikolay Mitrofanovich Krylov died on May 11, 1955.
  Fact 0.2: Nikolay Mitrofanovich Krylov's Russian name is Николай Митрофанович Крылов.
  Fact 0.3: Nikolay Mitrofanovich Krylov's Ukrainian name is Микола Митрофанович Крилов.
  Fact 0.4: Nikolay Mitrofanovich Krylov was a Russian mathematician.
  Fact 0.5: Nikolay Mitrofanovich Krylov was a Soviet mathematician.
  Fact 0.6: Nikolay Mitrofanovich Krylov is known for works on interpolation.
  Fact 0.7: Nikolay Mitrofanovich Krylov is known for works on non-linear mechanics.
  Fact 0.8: Nikolay Mitrofanovich Krylov is known for works on numerical methods for solving equations of mathematical physics.
Sentence 1: Anatoly Timofeevich Fomenko (Russian: Анато́лий Тимофе́евич Фоме́нко ) (born 13 March 1945 in Stalino, USSR) is a Soviet and Russian mathematician, professor at Moscow State University, well known as a topologist, and a member of the Russian Academy of Sciences.
  Fact 1.0: Anatoly Timofeevich Fomenko's Russian name is Анатолий Тимофеевич Фоменко.
  Fact 1.1: Anatoly Timofeevich Fomenko was born on 13 March 1945 in Stalino, USSR.
  Fact 1.2: Anatoly Timofeevich Fomenko is a Soviet mathematician.
  Fact 1.3: Anatoly Timofeevich Fomenko is a Russian mathematician.
  Fact 1.4: Anatoly Timofeevich Fomenko is a professor at Moscow State University.
  Fact 1.5: Anatoly Timofeevich Fomenko is well known as a topologist.
  Fact 1.6: Anatoly Timofeevich Fomenko is a member of the Russian Academy of Sciences.

Retrieved items:
<item 1>
Alan Kamil
Alan C. "Al" Kamil is an American experimental psychologist.

 He is the Director, School of Biological Sciences and George Holmes Professor of Biological Sciences and Psychology at the University of Nebraska, Lincoln.

 Kamil's work focusses on the evolution of memory and adaptive specializations of learning in many animal species, especially the Clark's nutcracker and other
birds.

 Kamil has published peer reviewed articles on both theoretical aspects of comparative psychology and animal cognition, and on empirical studies of animal
learning and memory.

 In 2013 Kamil was honoured by the Comparative Cognition Society for his contributions to the study of animal cognition.
</item 1>

<item 2>
Elem Klimov
Elem Germanovich Klimov (Russian: Эле́м Ге́рманович Кли́мов ; 9 July 1933 – 26 October 2003) was a Soviet Russian film director.

 He studied at VGIK, and was married to film director Larisa Shepitko.

 Klimov is best known in the West for his final film, 1985's "Come and See" ("Иди и смотри"), which follows a teenage boy in German-occupied Belarus during the
German-Soviet War and is often considered one of the greatest war films ever made.

 He also directed dark comedies, children's movies, and historical pictures.
</item 2>

<item 3>
Anatoly Maltsev
Anatoly Ivanovich Maltsev (also: Malcev, Mal'cev; Russian: Анато́лий Ива́нович Ма́льцев; 27 November N.S./14 November O.S. 1909, Moscow Governorate – 7 June
1967, Novosibirsk) was born in Misheronsky, near Moscow, and died in Novosibirsk, USSR.

 He was a mathematician noted for his work on the decidability of various algebraic groups. Malcev algebras (generalisations of Lie algebras) are named after
him.
</item 3>

<item 4>
Martemyan Ryutin
Martemyan Nikitich Ryutin (Russian: Мартемья́н Ники́тич Рю́тин ) (1890–1937) was a Russian Marxist revolutionary, and a political functionary of the Russian
Communist Party.

 Ryutin is best remembered as the leader of a pro-peasant political faction organized against Soviet leader Joseph Stalin in the early 1930s and as the primary
author of a 200-page oppositional platform.

 Ryutin was arrested by the Soviet secret police, along with his co-thinkers, in what has come to be known as the Ryutin Affair.

 He was executed in January 1937 as part of the Yezhovshchina (Great Purge) conducted against political oppositionists and suspected economic "wreckers" and
spies.
</item 4>

<item 5>
Vladimir Danilevich
Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич ; 4 September 1924 — 9 October 2001) was well-known Soviet and Russian Animator: who
successfully worked as the film director, the screenwriter, the art director and the animator.
</item 5>

<item 6>
Anatoly Fomenko
Anatoly Timofeevich Fomenko (Russian: Анато́лий Тимофе́евич Фоме́нко ) (born 13 March 1945 in Stalino, USSR) is a Soviet and Russian mathematician, professor at
Moscow State University, well known as a topologist, and a member of the Russian Academy of Sciences.

 He is author of a pseudoscientific theory known as New Chronology.

 He is also a member of the Russian Academy of Natural Sciences (1991).
</item 6>

<item 7>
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
</item 7>

<item 8>
Anatoly Lunacharsky
Anatoly Vasilyevich Lunacharsky (Russian: Анато́лий Васи́льевич Лунача́рский , , 23 November [O.S. 11 November] 1875 – 26 December 1933) was a Russian Marxist
revolutionary and the first Soviet People's Commissar of Education responsible for culture and education.

 He was active as an art critic and journalist throughout his career.
</item 8>

<item 9>
Nicolai V. Krylov
Nicolai Vladimirovich Krylov (Russian: Никола́й Влади́мирович Крыло́в ; born 5 June 1941) is a Russian mathematician specializing in partial differential
equations, particularly stochastic partial differential equations and diffusion processes.

 Krylov studied at Lomonosov University, where he in 1966 under E. B. Dynkin attained a doctoral candidate title (similar to a PhD) and in 1973 a Russian
doctoral degree (somewhat more prestigious than a PhD).

 He taught from 1966 to 1990 at the Lomonosov University and is since 1990 a professor at the University of Minnesota.

 At the beginning of his career (starting from 1963) he, in collaboration with Dynkin, worked on nonlinear stochastic control theory, making advances in the
study of convex, nonlinear partial equations of 2nd order ("i.e." Bellman equations), which were examined with stochastic methods.
</item 9>

<item 10>
Lev Kuleshov
Lev Vladimirovich Kuleshov (Russian: Лев Влади́мирович Кулешо́в ; 13 January [O.S. 1 January] 1899 – 29 March 1970) was a Russian and Soviet filmmaker and film
theorist, one of the founders of the world's first film school, the Moscow Film School.

 He was given the title People's Artist of the RSFSR in 1969.

 He was intimately involved in development of the style of film making known as Soviet montage, especially it's psychological underpinning, including the use of
editing and the cut to emotionally influence the audience, a principle known as the Kuleshov effect.

 He also developed the theory of creative geography, which is the use of the action around a cut to connect otherwise disparate settings into a cohesive
narrative.
</item 10>

<item 11>
Vladimir Arnold
Vladimir Igorevich Arnold (alternative spelling Arnol'd, Russian: Влади́мир И́горевич Арно́льд , 12 June 1937 – 3 June 2010) was a Soviet and Russian
mathematician.

 While he is best known for the Kolmogorov–Arnold–Moser theorem regarding the stability of integrable systems, he made important contributions in several areas
including dynamical systems theory, catastrophe theory, topology, algebraic geometry, symplectic geometry, differential equations, classical mechanics,
hydrodynamics and singularity theory, including posing the ADE classification problem, since his first main result—the solution of Hilbert's thirteenth problem
in 1957 at the age of 19.
</item 11>

<item 12>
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
</item 12>

<item 13>
Nikola Mladenov
Nikola Mladenov (Macedonian: Никола Младенов ; 10 March 1964 – 26 March 2013) was a Macedonian journalist, actor, founder and managing editor of the weekly
newspaper "Fokus", widely regarded as one of the most reputable journalists in Macedonia, who along with his colleagues from the newspaper "Mlad borec" is
considered to have laid the basis for the pluralistic principles in the Macedonian journalism.

 The "Award for best research story of the year – Nikola Mladenov", which is awarded by the Macedonian Institute for Media, is named after him.
</item 13>

<item 14>
Nikolay Speshnev
Nikolay Alexandrovich Speshnev (Russian: Николай Александрович Спе́шнев; 1821, Kursk - 1882, St. Petersburg) was a 19th-century Russian aristocrat and political
activist, best known for his involvement with the pro-socialist literary discussion group the Petrashevsky Circle.

 He formed a secret revolutionary society from among the members of the circle, which included the young Fyodor Dostoevsky.

 After the government of Tsar Nicholas I arrested the members of the Petrashevsky Circle in 1849, Speshnev was interrogated, threatened with torture, and
eventually sentenced, along with Dostoevsky, Petrashevsky and others, to execution by firing squad.

 The sentence was commuted to hard labour in Siberia, but the prisoners were only informed of this after enduring a mock execution.
</item 14>

<item 15>
Vladimir Semenikhin
Vladimir Anatolievich Semenikhin (born August 31, 1967) is a Russian businessman, philanthropist, art collector and honorary consul.

 Semenikhin is the president of the Ekaterina Cultural Foundation, Chairman of the board of directors at Stroyteks Group of companies and the Honorary Consul of
Kazakhstan in the Principality of Monaco.
</item 15>

<item 16>
Pavel Iustinovich Marikovsky
Pavel Iustinovich Marikovsky (Russian: Павел Иустинович Мариковский ; July 28, 1912 – November 10, 2008) was a Russian entomologist, arachnologist, and popular
science author known for his research in ants and the insect fauna of Kazakhstan and Central Asia, as well as over 60 popular science books, which made him one
of the most popular science promoters of the former Soviet Union.

 His 1954 monograph "Tarantula and Karakurt" ("Тарантул и Каракурт ") is still used by zoologists, and his most popular general science books include "For the
Young Entomologist", "In Talas Alatau" and "Across the Semirechye".

 He served in the Great Patriotic War (the Eastern Front of World War II), earning several honors including Order of the Red Star, Order of the Patriotic War,
and Order of the Badge of Honour.
</item 16>

<item 17>
Semyon Aranovich Gershgorin
Semyon Aronovich Gershgorin (August 24, 1901 – May 30, 1933) was a Soviet (born in Pruzhany, Belarus, Russian Empire) mathematician.

 He began as a student at the Petrograd Technological Institute in 1923, became a Professor in 1930, and was given an appointment at the Leningrad Mechanical
Engineering Institute in the same year.

 His contributions include the Gershgorin circle theorem.
</item 17>

<item 18>
Aleksandr Ivanovsky
Aleksandr Ivanovsky (1881–1968) was a Russian screenwriter and film director who worked during the Soviet era.

 Ivanovsky was awarded the Stalin Prize in 1941, for his work on the 1940 film "Musical Story".

 His 1944 operetta film "Silva" was one of the most popular releases in the Soviet Union that year.
</item 18>

<item 19>
Nikolay Mitrofanovich Krylov
Nikolay Mitrofanovich Krylov (Russian: Никола́й Митрофа́нович Крыло́в , Ukrainian: Микола Митрофанович Крилов ) (29 November [O.S. 17 November] 1879 – May 11,
1955) was a Russian and Soviet mathematician known for works on interpolation, non-linear mechanics, and numerical methods for solving equations of mathematical
physics.
</item 19>

<item 20>
Graph query row:
person1: Nikolay Mitrofanovich Krylov
occupation1: mathematician
connection1: None
sharedConnection: None
connection2: None
person2: Anatoly Timofeevich Fomenko
occupation2: ['mathematician', 'professor', 'topologist']
</item 20>
=== END ITEM id=91a3af3225ee2b42 ===

=== ITEM id=78a8aa4a090b93ee ===
Gold sentences and facts:
Sentence 0:  The song is one of only two Van Halen tracks featuring Sammy Hagar playing a rhythm guitar part, which he played on a Gibson acoustic.
  Fact 0.0: The song is one of only two Van Halen tracks featuring Sammy Hagar playing a rhythm guitar part.
  Fact 0.1: Sammy Hagar played the rhythm guitar part on a Gibson acoustic.
Sentence 1: OU812 (pronounced "Oh You Ate One Too") is the eighth studio album by American hard rock band Van Halen, released in 1988, and the second to feature vocalist Sammy Hagar.
  Fact 1.0: OU812 is pronounced 'Oh You Ate One Too'.
  Fact 1.1: OU812 is the eighth studio album by American hard rock band Van Halen.
  Fact 1.2: OU812 was released in 1988.
  Fact 1.3: OU812 is the second Van Halen album to feature vocalist Sammy Hagar.

Retrieved items:
<item 1>
Steve Augeri is an American rock singer known for Tall Stories, Tyketto, and Journey. English multi-instrumentalist Steve Winwood performed with the Spencer
Davis Group, Traffic, and Blind Faith; his debut solo album reached UK No. 12, while two compilations document his work. His 1986 hit “Back in the High Life
Again” topped the US Adult Contemporary chart for three weeks. Pedal-steel guitarist Speedy West played with Jimmy Bryant and on recordings by Tennessee
</item 1>

<item 2>
Praises to the War Machine
Praises to the War Machine is the debut and only solo release/album by heavy metal vocalist Warrel Dane from Nevermore, released on April 25, 2008.

 The album was produced by Peter Wichers, who was tapped by Dane to work on the album while Wichers was still a member of Soilwork.

 After leaving that band in 2007, Wichers co-wrote the album with Dane and played on eight of its tracks.

 Soilwork drummer Dirk Verbeuren and former Himsa guitarist Matt Wicklund also played on the album.

 Nevermore guitarist Jeff Loomis and the band's touring guitarist at the time Chris Broderick make guest appearances, along with James Murphy, who had performed
on the Nevermore album "This Godless Endeavor".

 "Praises to the War Machine" includes two cover songs, The Sisters of Mercy's "Lucretia My Reflection" and "Patterns" by Paul Simon.

 Dane had previously covered a Simon song on Nevermore's album "Dead Heart in a Dead World".
</item 2>

<item 3>
The Year of the Voyager
The Year Of The Voyager is a double DVD/CD released by Nevermore.

 It was released in Europe on October 20, 2008 and in North America on November 25, 2008 via Century Media.

 The set covers the "This Godless Endeavor" touring cycle, starting with live footage from the U.S. Gigantour 2005, the Metal Mania festival 2006 in Poland, the
Wacken Open Air festival in 2006 in Germany and the main DVD show recorded at the Zeche in Bochum, Germany.

 Bonus material includes two songs from Century Media USA 10th Anniversary Party 2001, all promo videos and an interview with singer Warrel Dane which was
recorded at the Roax Film Studios in Berlin in the spring of 2008.
</item 3>

<item 4>
The Cold Nose
The Cold Nose is the debut album by Department of Eagles.

 It has been reissued twice.

 It was originally released in the US as The Whitey On The Moon UK LP on Isota Records on October 21, 2003, and reissued in the UK as The Cold Nose on Melodic
Records on January 8, 2008.

 The American Dust October 7, 2008 US reissue contains four bonus tracks.

 The album is sample-heavy and multilayered.

 The second track, "Sailing By Night," contains a sample of the song "Meetings Along The Edge" from the Philip Glass and Ravi Shankar project "Passages", as
well as a sample from the Yellow Magic Orchestra track, Rydeen.

 The third track "Noam Chomsky Spring Break 2002" samples the Regina Spektor song "Prisoners".

 It also samples Astor Piazzolla's composition "Oblivion" in the opening and closing sequences.
</item 4>

<item 5>
Arrival (Journey album)
Arrival is the eleventh studio album by the American rock band Journey, released in the United States in 2001.

 A version with one substituted song was released in Japan in 2000.

 The album was the band's first full-length studio album with new lead vocalist Steve Augeri, who replaced popular frontman Steve Perry, and with Deen
Castronovo, who replaced Steve Smith as the band's drummer.
</item 5>

<item 6>
Hoarse &amp; Roaring
Hoarse & Roaring is the debut full-length album by neofolk band Parlor Hawk, released in 2010 on Northplatte Records.

 The album was produced by Joshua James and featured Neon Trees bassist Branden Campbell on each track (except "Saddest Song") as well as Fictionist member
Stuart Maxfield on the tracks "14 Years" and "Home".

 It was mixed by Todd Burke (Ben Harper, Jack Johnson) and mastered by Reuben Cohen (Edward Sharpe & The Magnetic Zeros, Bruno Mars).
</item 6>

<item 7>
OU812 Tour
The OU812 Tour was a concert tour by hard rock band Van Halen.

 It was the second tour to include dates in Japan, and was the second with Sammy Hagar as vocalist (who had settled into the role more by this point).

 It followed the Monsters of Rock Tour 1988, which had formed the first part of the promotion for the "OU812" album.
</item 7>

<item 8>
Keisuke Kuwata (album)
Keisuke Kuwata is the eponymous studio album recorded by Keisuke Kuwata, a frontman of the Japanese rock band Southern All Stars.

 It was released by Taishita label under the Victor Entertainment in July 1988, shortly after the 10th anniversary of the band.

 Aside from the 1982 live recording album "Kamon Yuzo and Victor Wheels Live" released under the pseudonym Yūzō Kamon, it was first Kuwata's solo effort.
</item 8>

<item 9>
&quot;Happy&quot; in Galoshes
"Happy" in Galoshes is the second solo album by American rock singer Scott Weiland.

 Weiland, known for his roles as the lead singer in Stone Temple Pilots and Velvet Revolver, released his first album, "12 Bar Blues" in 1998.

 Ten years later, ""Happy" in Galoshes" served as the official follow-up.

 Two versions have been released, a single disc and double disc deluxe version—the deluxe edition offers a second disc of 10 extra tracks.

 The album was released November 25, 2008 on Weiland's own Softdrive Records.

 Produced by Doug Grean and Scott Weiland, with select tracks recorded by Steve Albini, the album features guest appearances by Paul Oakenfold and No Doubt
members Adrian Young, Tony Kanal, and Tom Dumont.

 Oakenfold appears on a cover of David Bowie's "Fame."

 Weiland has cited Bowie as one of his main influences.
</item 9>

<item 10>
Go Too
Go Too (1977) is Go's third album.

 Go was founded by Stomu Yamashta, Steve Winwood and Michael Shrieve.

 For this album, Jess Roden replaced Steve Winwood (who had left the group).

 The style of the music became modified accordingly.

 In addition, Linda Lewis was hired as a singer.

 Together with Paul Jackson, Jr. and the orchestra of Martyn Ford the album unified various soundscapes.
</item 10>

<item 11>
Joe Gooch
Joe Gooch (born 3 May 1977) was Ten Years After's most recent lead vocalist and lead guitarist.
</item 11>

<item 12>
Last Time Around
Last Time Around is the third and final album by folk rock band Buffalo Springfield.

 Released 1968, it featured Neil Young, Stephen Stills, Richie Furay, Dewey Martin, Bruce Palmer, and Jim Messina, who also worked as producer and a recording
engineer.
</item 12>

<item 13>
Finish What Ya Started
"Finish What Ya Started" is a song by Van Halen taken from their 1988 album "OU812".

 Despite the album being seemingly complete, Eddie Van Halen came up with the riff at 2 in the morning and went down to his then-neighbor Sammy Hagar to show
it.

 Hagar let Eddie in, and the two played guitars in his balcony until they had a completed song.

 Once Eddie left, Hagar decided to write the lyrics despite being late at night.

 The theme wound up being unfulfilled sex, summed up by Hagar as "blue balls.

 In the song, Eddie Van Halen recorded his guitar part on a Fender Stratocaster plugged direct into the studio mixing console.

 The song is one of only two Van Halen tracks featuring Sammy Hagar playing a rhythm guitar part, which he played on a Gibson acoustic.
</item 13>

<item 14>
Keisuke Kuwata
Keisuke Kuwata (桑田 佳祐 , Kuwata Keisuke , born February 26, 1956) is a Japanese multi-instrumentalist, singer-songwriter, and frontman for the Southern All
Stars, as well of his own solo band, the Kuwata band.

 He has also done significant amount of scoring music for films.

 He went to Aoyama Gakuin University.
</item 14>

<item 15>
- **Quiet Riot 10** (2014), the band’s twelfth studio album and first since reuniting in 2010, features Jizzy Pearl on six new studio tracks; its final four
tracks are live performances with Kevin DuBrow, who died in 2007.
- **Inner Secrets** (1978), Santana’s ninth album, shifted toward album-oriented rock. “Stormy” and “One Chain” were hits; “Well All Right” reached No.
</item 15>

<item 16>
The entries cover songs and recordings spanning R&B, rock, pop, and folk. Highlights include Johnny Otis’s 1958 “Willie and the Hand Jive” (US #9), later
covered by Eric Clapton (#26) and George Thorogood; Van Halen’s “Finish What Ya Started,” co-written overnight by Eddie Van Halen and Sammy Hagar; and Johnny
Otis’s “Every Beat of My Heart,” later a major hit for the Pips.
</item 16>

<item 17>
The entries profile rock, punk, and metal albums, bands, and musicians. Fuel’s *Puppet Strings* (2014) reunited singer Brett Scallions but featured none of the
prior album’s recording personnel. Jizzy Pearl sang on Quiet Riot’s *10* and L.A. Guns’ *Shrinking Violet*. Other subjects include J. Geils Band, Green Day side
projects and collaborators, Glassjaw and Daryl Palumbo, Clearview 77, Sons of Abraham,
</item 17>

<item 18>
OU812
OU812 (pronounced "Oh You Ate One Too") is the eighth studio album by American hard rock band Van Halen, released in 1988, and the second to feature vocalist
Sammy Hagar.

 Van Halen started work on the album in September 1987 and completed it in April 1988, just one month before its release.
</item 18>

<item 19>
Toshi (musician)
Toshimitsu Deyama (出山利三 , Deyama Toshimitsu , born October 10, 1965 in Tateyama, Chiba) , known exclusively by his stage name Toshi, is a Japanese singer and
songwriter.

 He is best known as the lead vocalist and a co-founder of the heavy metal band X Japan, which disbanded in 1997.

 Toshi then went on to have an extensive solo career.

 In 2007, X Japan reunited and began an ongoing world tour in 2010.

 His distinctive, impassioned tenor vocals have been compared to those of Steve Perry.
</item 19>

<item 20>
Keiko Utoku
Keiko Utoku (宇徳敬子 , "Utoku Keiko" , born April 7, 1967 in Izumi, Kagoshima, Japan) is a Japanese singer and songwriter under UK Sweet label.Keiko made first
debut with chorus part in band B.B.Queens then joined with J-pop female band Mi-Ke from 1991 to 1993, before starting a solo career.

 As a child, Utoku listened to a lot of music, including music made by Momoe Yamaguchi.

 She has written and sung many songs, such as "Wasurenagusa", and Sonic the Hedgehog fans remember her for her vocal work in the original version of the Sonic
CD video game's opening and closing themes in Japan and Europe, "Sonic – You Can Do Anything" and "Cosmic Eternity – Believe In Yourself" in 1993.

 In addition, she also provided Sonic's vocals in the game.

 At recent dates, she has released 15 singles, 5 digital singles, 4 studio albums, 1 mini and 2 best albums.
</item 20>
=== END ITEM id=78a8aa4a090b93ee ===

=== ITEM id=7b8bbfbcefc44192 ===
Gold sentences and facts:
Sentence 0: Haringey Heartlands is a currently ongoing urban regeneration project in the London Borough of Haringey, in north London, England.
  Fact 0.0: Haringey Heartlands is an urban regeneration project.
  Fact 0.1: Haringey Heartlands is currently ongoing.
  Fact 0.2: Haringey Heartlands is in the London Borough of Haringey.
  Fact 0.3: The London Borough of Haringey is in north London, England.
Sentence 1: The Mall Wood Green is a large shopping centre and residential complex in Wood Green, north London.
  Fact 1.0: The Mall Wood Green is a large shopping centre.
  Fact 1.1: The Mall Wood Green is a residential complex.
  Fact 1.2: The Mall Wood Green is in Wood Green, north London.

Retrieved items:
<item 1>
White Hart Lane Community Sports Centre
White Hart Lane Community Sports Centre, also known as the New River Stadium is a rugby league and athletics stadium in Wood Green, Haringey, north London,
England that is home to London Skolars rugby league club, Enfield and Haringey Athletic Club, Wood Green Weightlifting Club, Hashtag United F.C. (YouTube based
football club), Haringey Rhinos rugby union club, Haringey Cycling Club, and the Next Level Football League.
</item 1>

<item 2>
Great Neck, NY, encompasses nine North Hempstead villages/hamlets (~40,000 residents), five ZIP codes and one school district; Saddle Rock is its Blue Ribbon
K–5 school. Floral Park village had 15,863 residents in 2010. Old Country Road serves central Nassau shopping and partly borders Hempstead/North Hempstead. Long
Island’s 75-mile outer barrier separates lagoons from the Atlantic. The Nassau Herald serves Five Towns. Other entries describe
</item 2>

<item 3>
Haringey Heartlands
Haringey Heartlands is a currently ongoing urban regeneration project in the London Borough of Haringey, in north London, England.

 The site is located west of Shopping City in Wood Green.

 The aim of the development is "to create a vibrant and attractive new urban quarter which acts as the civic and cultural Heart of Haringey, integrating with
and benefiting wider communities."
</item 3>

<item 4>
Wood Green Town F.C.
Wood Green Town Football Club was a football club based in Tottenham in the London Borough of Haringey, England.

 Formed in 1911 as a breakaway from Tufnell Park, they merged with Edmonton (a descendent of Tufnell Park) in 1973 to form Edmonton & Haringey.

 During their history the club were known as Tufnell Spartans, Wood Green, Wood Green Town and Haringey Borough.
</item 4>

<item 5>
Winter Hill (North West England)
Winter Hill is a hill on the border of the boroughs of Chorley, Blackburn with Darwen and Bolton, in North West England.

 It is located on Rivington Moor, Chorley and is 1496 ft high.

 Part of the West Pennine Moors, it is a popular walking area, and has been the site of mining activity, aeroplane disasters and murders.
</item 5>

<item 6>
Pavis Wood
Pavis Wood is an area of woodland on a hill located near Hastoe in Tring, north-western Hertfordshire, England.

 A point on its eastern slopes is the highest point in the county of Hertfordshire at 244 m (801 ft).

 The area is often considered as ancient woodland containing a wide variety of plants such as the yellow pimpernel and wood melick.

 A bridleway crosses the woodland which can be accessed throughout the year as well as the Ridgeway National Trail which is dominated mainly by beech, oak and
ash.
</item 6>

<item 7>
Alexandra Palace railway station
Alexandra Palace railway station (originally named Wood Green and later Wood Green (Alexandra Park)) is in the London Borough of Haringey in north London, and
is in Zone 3.

 The station, and all trains serving it, are operated by Great Northern.

 Trains mostly go to and from Moorgate on weekdays and weekends.
</item 7>

<item 8>
Hounsfield Heights/Briar Hill, Calgary
Hounsfield Heights/Briar Hill is an inner suburban neighbourhood in northwest Calgary, Alberta, Canada.

 Located north of the Hillhurst and West Hillhurst communities, the boundaries of the district are 16th Avenue N (Trans-Canada Highway)to the north; 14th Street
W to the east; Lane north of 7th Avenue N to 19th Street W and 8th Avenue N to the south; and Crowchild Trail, 12th Avenue N, Juniper Road, and 22nd Street W to
the west.

 Lions Park C-Train station is located within the community.

 The community is built on an escarpment and is popular for its views of downtown to the south and the Rocky Mountains to the west.
</item 8>

<item 9>
The Mall Wood Green
The Mall Wood Green is a large shopping centre and residential complex in Wood Green, north London.

 It is generally still referred to by its former name of Wood Green Shopping City; the signage on the building still uses that name.
</item 9>

<item 10>
Harris Museum
The Harris Museum, Art Gallery & Preston Free Public Library is a Grade I listed museum building in Preston.
</item 10>

<item 11>
Westminster St Margaret and St John
St Margaret was an ancient parish in the City and Liberty of Westminster and the county of Middlesex.

 It included the core of modern Westminster, including the Palace of Westminster and the area around, but not including Westminster Abbey.

 In 1727 it was divided into St Margaret's and St John's, to coincide with the building of the Church of St John the Evangelist, constructed by the Commission
for Building Fifty New Churches in Smith Square to meet the demands of the growing population, but there continued to be a single vestry for the parishes of St
Margaret and St John.

 This was reformed in 1855 by the Metropolis Management Act, and the two parishes formed the Westminster District until 1887.

 In 1889 St Margaret and St John became part of the County of London.

 The vestry was abolished in 1900, to be replaced by Westminster City Council, but St Margaret and St John continued to have a nominal existence until 1922.
</item 11>

<item 12>
The entries span UK transport, places, churches and heritage: Rosyth station serves the naval dockyard; Wood Green and Hounsfield Heights/Briar Hill are
described, as are West Midlands railways and Black Country attractions. Church histories include St Paul’s London and Rockhampton, Guildford Cathedral, York
Minster, and churches in Karlsøy, Manhattan, Istanbul, Ballston Spa and Iowa City. Other subjects include marine-freight firms, City Cruises, London landmarks,
ecc
</item 12>

<item 13>
London Skolars
London Skolars R.L.F.C. are a professional rugby league club based at the New River Stadium, Wood Green, Haringey in north London.

 They were founded in 1995 and have been professional since 2003, operating in the Kingstone Press League 1 in the 2015 season.

 They also run an A-team (formerly known as "Haringey Hornets") that play in the South Premier Division of the Rugby League Conference.
</item 13>

<item 14>
Wood Green War Memorial
The Wood Green War Memorial is located on the High Road, Wood Green, in the London Borough of Haringey.

 It was erected in 1920 and paid for by public subscription of the people of Wood Green to remember the men of the area who died during the First World War.

 It was subsequently adapted to include the dead of the Second World War.

 It is grade II listed with Historic England.
</item 14>

<item 15>
Heartlands High School
Heartlands High School is a state secondary school located in Wood Green in the London Borough of Haringey.

 It welcomed its first students in September 2010.

 The headteacher is Mr. Simon Garrill.
</item 15>

<item 16>
Haringey London Borough Council
Haringey London Borough Council is the local authority for the London Borough of Haringey in Greater London, England.

 It is a London borough council, one of 32 in the United Kingdom capital of London.

 Haringey is divided into 19 wards, each electing three councillors.

 Haringey London Borough Council comprises 48 Labour Party councillors, and 9 Liberal Democrats.

 The council was created by the London Government Act 1963 and replaced three local authorities: Hornsey Borough Council, Tottenham Borough Council and Wood
Green Borough Council.

 The next election to the authority will be in 2018.
</item 16>

<item 17>
The Harris Museum, Art Gallery & Preston Free Public Library is a Grade I listed building in Preston. Lichfield’s Minster Pool, formed in the 11th century to
power a mill and defend the Cathedral Close, became a public amenity after the mill’s demolition in 1856. Cheshire’s adjacent medieval hunting forests of Mara
and Mondrem covered over 60 square miles and held boar and deer. Dean Mills Reservoir lies high on Winter Hill, north of Bolton.
</item 17>

<item 18>
Doughty Street
Doughty Street is a broad tree lined street in the Holborn district of the London Borough of Camden.

 The southern part is a continuation of the short John Street, which comes off Theobald's Road.

 The northern part crosses Guilford Street and ends at Mecklenburgh Square.

 The street is named after a landlord of the area at the time it was built, Henry Doughty.
</item 18>

<item 19>
Wood Green tube station
Wood Green is a London Underground station on the Piccadilly line.

 The station is between Turnpike Lane and Bounds Green stations and is in Travelcard Zone 3.

 It is located at junction of High Road, Wood Green and Lordship Lane.

 It serves Wood Green Shopping City and the nearby Haringey Council administrative complex as well as a densely populated residential area.

 It is also the closest tube station to the Alexandra Palace Venue.
</item 19>

<item 20>
Hounsfield Heights/Briar Hill is a Calgary neighbourhood on an escarpment, known for city and mountain views, with Lions Park C-Train station. North London’s
Wood Green features the Mall (still signed “Wood Green Shopping City”), Zone 3 Underground and Alexandra Palace rail stations, and White Hart Lane Community
Sports Centre/New River Stadium, home to several sports clubs. Other entries cover Heartlands High School, the ongoing Haringey Heartlands regeneration,
Haringey Council, and
</item 20>
=== END ITEM id=7b8bbfbcefc44192 ===

=== ITEM id=5a83f8dd140f8a56 ===
Gold sentences and facts:
Sentence 0: Spektor wrote and recorded the main title theme song , `` You 've Got Time '' , for the Netflix Original series Orange Is the New Black , which premiered in July 2013 . It was nominated in the Best Song Written for Visual Media category at the 56th Annual Grammy Awards .
  Fact 0.0: Spektor wrote the main title theme song 'You've Got Time' for the Netflix Original series Orange Is the New Black.
  Fact 0.1: Spektor recorded the main title theme song 'You've Got Time' for the Netflix Original series Orange Is the New Black.
  Fact 0.2: Orange Is the New Black premiered in July 2013.
  Fact 0.3: 'You've Got Time' was nominated in the Best Song Written for Visual Media category at the 56th Annual Grammy Awards.
Sentence 1: Regina wrote and recorded `` You 've Got Time '' to be the theme song for the Netflix Original Series Orange is the New Black which premiered in 2013 . Spektor was approached by the show 's creator , Jenji Kohan , to create the opening number .
  Fact 1.0: Regina wrote 'You've Got Time' to be the theme song for the Netflix Original Series Orange is the New Black.
  Fact 1.1: Regina recorded 'You've Got Time' to be the theme song for the Netflix Original Series Orange is the New Black.
  Fact 1.2: Orange is the New Black premiered in 2013.
  Fact 1.3: Spektor was approached by the show's creator, Jenji Kohan, to create the opening number.

Retrieved items:
<item 1>
The references document Regina Spektor’s music and career, including her Grammy nomination for *Remember Us to Life*, Steinway artist status, a *While My Guitar
Gently Weeps* cover, and work on *Orange Is the New Black*’s theme and a Grimm-inspired musical. They also cover interviews and performances, her Moscow return,
family and son, and benefit appearances supporting Planned Parenthood and HIAS.
</item 1>

<item 2>
Crazy Eyes (character)
She also earned a nomination at the 46th NAACP Image Awards for Outstanding Actress in a Comedy Series . Aduba 's season 3 performance earned another
Outstanding Performance by a Female Actor in a Comedy Series win for the 22nd Screen Actors Guild Awards . She earned a second nomination for Outstanding
Actress in a Comedy Series at the 47th NAACP Image Awards . She also earned a Best Supporting Actress -- Series , Miniseries or Television Film at the 73rd
Golden Globe Awards . At the 69th Primetime Emmy Awards , Aduba was again nominated for the Primetime Emmy Award for Outstanding Supporting Actress in a Drama
Series . See also ( edit ) List of Orange Is the New Black characters References ( edit ) Jump up ^ Andreeva , Nellie ( August 8 , 2013 ) . `` Uzo Aduba Upped
To Regular On ' Orange Is The New Black ' , Steven Culp In ' Revolution ' '' . Deadline.com . Retrieved September 5 , 2014 .
</item 2>

<item 3>
NBC Sunday Night Football
Singer Pink sang the theme song for the broadcast in 2006 , a reworking of the Joan Jett song `` I Hate Myself for Loving You '' retitled `` Waiting All Day for
Sunday Night '' . Several alternative versions were used throughout the season , substituting different lyrics when appropriate ( such as `` Waiting All Year
For Opening Night '' ) . In 2007 , country singer Faith Hill replaced Pink as the singer of the opening theme , and a new arrangement of the Joan Jett song
coincided with her debut . The Faith Hill intro , in particular , was not without criticism and parody . The intro was lampooned in the October 9 , 2010 episode
of Saturday Night Live , with host Jane Lynch as Hill ( with Jason Sudeikis as Al Michaels and Bill Hader as Cris Collinsworth ) . In the 30 Rock episode ``
Season 4 '' , the character of Jenna Maroney ( Jane Krakowski ) sings what appears to be an allusion to the Faith Hill intro for NBC 's fictional Tennis Night
in America program .
</item 3>

<item 4>
Crazy Eyes (character)
September 17 , 2017 . Retrieved September 20 , 2017 . ( hide ) Orange Is the New Black Characters Piper Chapman Alex Vause Crazy Eyes Nicky Nichols Tiffany
Doggett Lorna Morello Miss Rosa Poussey Washington Seasons `` Lesbian Request Denied '' 5 Related Piper Kerman Orange Is the New Black : My Year in a Women 's
Prison `` You 've Got Time '' Retrieved from `` https://en.wikipedia.org/w/index.php?title=Crazy_Eyes_(character)&oldid=814872296 '' Categories : Orange Is the
New Black characters Fictional adoptees Fictional African - American people Fictional characters introduced in 2013 Fictional criminals Fictional lesbians
Fictional prison escapees Fictional writers Fictional LGBT characters in television Fictional inmates in American federal prisons Hidden categories : Use mdy
dates from September 2016 Articles needing additional references from June 2017 All articles needing additional references Talk Contents About Wikipedia Türkçe
Edit links This page was last edited on 11 December 2017 , at 12 : 19 . About Wikipedia
</item 4>

<item 5>
Stranger Things
The show 's theme is based on an unused work Stein composed much earlier that ended up in the library of work they shared with the production staff , who
thought that with some reworking would be good for the opening credits . In addition to original music , Stranger Things features period music from artists
including The Clash , Joy Division , Toto , New Order , The Bangles , Foreigner , Echo and the Bunnymen , Peter Gabriel , and Corey Hart , as well as excerpts
from Tangerine Dream , John Carpenter , and Vangelis . In particular , The Clash 's `` Should I Stay or Should I Go '' was specifically picked to play at
pivotal moments of the story , such as when Will is trying to communicate with Joyce from the Upside Down . Soundtracks Stranger Things ' original soundtrack ,
consisting of 75 songs from Stein and Dixon split across two volumes , was released by Lakeshore Records . Digital release and streaming options were released
on August 10 and 19 , 2016 for the two volumes , respectively , while retail versions were available on September 16 and 23 , 2016 .
</item 5>

<item 6>
Regina Spektor
Slash Film . 2007 - 10 - 03 . Jump up ^ `` Music from the hit series , Weeds '' . Showtime . Archived from the original on 2009 - 10 - 02 . Jump up ^ `` How
Regina Spektor Wrote The `` Orange Is The New Black '' Theme Song `` . BuzzFeed . Jump up ^ `` Regina Spektor - Begin to Hope - New York Magazine Music Review
'' . Nymag.com. 2006 - 06 - 12 . Retrieved 2015 - 08 - 24 . Jump up ^ Caspar Llewellyn Smith . `` Regina Spektor : ' Art comes from a different place ' '' . the
Guardian . Retrieved 23 August 2015 . Jump up ^ `` Regina Spektor '' . Facebook . Jump up ^ Michaud , Sarah ( April 1 , 2014 ) . `` Regina Spektor welcomes a
son '' . People . Retrieved April 2 , 2014 . Jump up ^ `` Regina Spektor : ' I See My Family ... In Everybody ' '' . NPR.
</item 6>

<item 7>
NBC’s Sunday Night Football theme began in 2006 with Pink singing “Waiting All Day for Sunday Night,” adapted from Joan Jett’s “I Hate Myself for Loving You.”
Faith Hill took over in 2007; her intro drew criticism and was spoofed by Saturday Night Live, 30 Rock and South Park. After Hill departed in 2013, Carrie
Underwood became the singer. Her versions included “Oh, Sunday Night” (2016), adapted from her duet “
</item 7>

<item 8>
NBC Sunday Night Football
A new Underwood - sung theme known as `` Oh , Sunday Night '' , which takes elements from her 2014 duet hit with Miranda Lambert , `` Somethin ' Bad '' ,
premiered with the opening game of the 2016 season on September 11 . For NBC 's coverage of Thursday Night Football , a capella group Pentatonix sings the
opening theme song called `` Weekend Go . '' The song is a reworked version of their original song `` Sing . '' NBC also used the `` TNF '' main theme music
called `` Ca n't Hold Us Down , '' performed by members of the Broadway orchestra for Hamilton . Show opening ( edit ) The song is at the centerpiece of the
opening montage , which has changed several times over the years . Underwood 's music has always played in the background over the official welcome after the
opening is completed and the teams take the field . 2006 ( edit ) For the first season , Pink appeared to sing from the top of a skyscraper as a helicopter
zoomed down on a city skyline with enlarged players Shaun Alexander , LaDainian Tomlinson and Tom Brady and the field , the results of computer - generated
imagery .
</item 8>

<item 9>
Crazy Eyes (character)
Deadline.com . Retrieved September 5 , 2014 . Jump up ^ Kohan , Jenji ( writer / creator ) ; Herrmann , Tara ( producer ) ; Burley , Mark ( producer ) ( May 13
, 2014 ) . Orange Is the New Black : Season 1 -- `` I Was n't Ready '' audio commentary ( Blu - ray ) . Lionsgate . Event occurs at 37 : 00 -- 37 : 30 . Jump up
^ `` Uzo Aduba '' . Internet Movie Database . Retrieved June 12 , 2015 . Jump up ^ `` Orange is the New Black Season 2 Episode 3 : Hugs Can Be Deceiving '' .
TV.com . Retrieved September 5 , 2014 . Jump up ^ Potts , Kimberly ( June 18 , 2014 ) . `` The 10 Best ' Orange Is the New Black ' Character Backstories '' .
Yahoo ! TV . Retrieved September 5 , 2014 . Jump up ^ White , Chelsea F.C. ( October 2 , 2013 ) . `` Spot the difference !
</item 9>

<item 10>
Regina Spektor’s tour for *What We Saw from the Cheap Seats* included Moscow, her first return since fleeing in 1989. Named a Steinway Artist in 2012, she wrote
“You’ve Got Time” for *Orange Is the New Black*; it received a Grammy nomination. Her seventh album, *Remember Us to Life*, was announced in July 2016 and
released September 30, preceded by “Bleeding Heart” and “Small Bill $.” Spe
</item 10>

<item 11>
Crazy Eyes (character)
Crazy Eyes ( character ) - wikipedia Crazy Eyes ( character ) Jump to : navigation , search Suzanne `` Crazy Eyes '' Warren Orange Is the New Black character
Uzo Aduba as Suzanne `` Crazy Eyes '' Warren in a promotional poster for season 2 of Orange Is the New Black First appearance `` I Was n't Ready '' Season 1 ,
episode 1 July 11 , 2013 Portrayed by Uzo Aduba Eden Wiggins ( at age 10 ) Taliyah Whitaker ( at age 5 ) Information Significant other ( s ) Maureen Kukudio (
ex-girlfriend ) Parents Pat and Dennis Warren Suzanne `` Crazy Eyes '' Warren is a fictional character played by Uzo Aduba on the Netflix series Orange Is the
New Black . Warren is portrayed as intelligent , but lacking in social skills , and prone to spiral into emotional outbursts when agitated . The character is
the only role that has received Emmy Award recognition both in the comedy and drama genres from the same show and only the second character to earn Emmy
recognition in both genres .
</item 11>

<item 12>
Suzanne “Crazy Eyes” Warren, played by Uzo Aduba in *Orange Is the New Black*, is intelligent and imaginative but socially isolated and emotionally volatile.
Longing for friendship, she becomes fixated on Piper, then is manipulated by Vee; later she writes a popular science-fiction erotica series and dates Maureen
Kukudio. Her imprisonment stems from accidentally causing a child’s death after inviting him home, unaware he was frightened. Aduba won Emmy awards for both
comedy and
</item 12>

<item 13>
Crazy Eyes (character)
Jump up ^ Schaefer , Megan ( June 3 , 2014 ) . `` ' Orange Is The New Black ' Season 1 Recap : Everything To Know Before The Season 2 Premiere '' .
International Business Times . Retrieved September 6 , 2014 . Jump up ^ Foster , Lewis ( June 19 , 2014 ) . `` Visual Summary : Orange Is The New Black Season 1
'' . Paste . Retrieved September 6 , 2014 . Jump up ^ O'Sullivan , Erin ( August 14 , 2013 ) . `` Orange Is The New Black : Uzo Aduba ( Suzanne Warren )
Promoted To Series Regular '' . Access Hollywood . Retrieved September 6 , 2014 . Jump up ^ Henderson , Danielle ( August 16 , 2013 ) . `` Orange Is the New
Black Episode Nine Recap : We Finally Experience the SHU '' . Vulture . Retrieved September 6 , 2014 . Jump up ^ `` Orange is the New Black Season 1 Episode 9 :
F * cksgiving : Episode Cast & Crew '' . TV.com .
</item 13>

<item 14>
Crazy Eyes (character)
`` Orange Is the New Black Reveals Crazy Eyes ' Tragic Crime '' . ENews . Retrieved 18 September 2017 . Jump up ^ Meltzer , Tom ( December 17 , 2013 ) . `` The
best TV of 2013 : No 6 -- Orange is the New Black ( Netflix ) : The US prison drama -- Netflix 's most - watched show of the year -- is a binge - watcher 's
dream : moreish and full of surprises '' . The Guardian . Retrieved October 5 , 2014 . Jump up ^ Jancelewicz , Chris ( July 3 , 2014 ) . `` Orange Is The New
Black Review : Time Behind Bars Should n't Be This Fun '' . The Huffington Post Canada . Retrieved October 6 , 2014 . Jump up ^ `` Primetime Emmy Awards 2014 :
The winners list '' . CNN . August 26 , 2014 . Retrieved September 4 , 2014 . Jump up ^ `` The International Press Academy Announces Nominations For The 18th
Annual Satellite Awards '' . PR Newswire .
</item 14>

<item 15>
Regina Spektor
Her world tour in support of What We Saw from the Cheap Seats included a performance in Moscow ; Spektor had not yet returned since fleeing with her family in
1989 . In 2012 , Spektor was christened an official `` Steinway Artist '' ; she plays Steinway & Sons pianos almost exclusively . Spektor wrote and recorded the
main title theme song , `` You 've Got Time '' , for the Netflix Original series Orange Is the New Black , which premiered in July 2013 . It was nominated in
the Best Song Written for Visual Media category at the 56th Annual Grammy Awards . 2016 -- present : Remember Us to Life ( edit ) Spektor announced her seventh
album , Remember Us to Life on July 21 , 2016 through her email newsletter . The album was released on September 30 , 2016 . The first single , `` Bleeding
Heart '' , was released July 22 , 2016 . The follow - up single , `` Small Bill $ '' , was released August 11 , 2016 .
</item 15>

<item 16>
NBC Sunday Night Football
Houston Chronicle . Retrieved September 18 , 2006 . Jump up ^ `` John Williams Sunday Night Football Theme -- Song -- MP3 Stream '' . IMEEM Music . Jump up ^ ``
Joel Beckerman Creates New Arrangement For This Year 's Superbowl ( sic ) '' . Man Made Music . SHM . Archived from the original on September 30 , 2011 .
Retrieved November 15 , 2011 . Jump up ^ Schlussel , Debbie ( August 2006 ) . `` From Hank to ... Pink ? : NFL Sunday Night Adds Unneeded Girl Power '' . Jump
up ^ `` ' Sunday Night Football ' Thinks Pink '' . Zap2it . Tribune Company . August 30 , 2006 . Retrieved September 19 , 2006 . Jump up ^ `` Multi-platinum pop
singer Pink performs `` NBC Sunday Night Football '' opening music `` . NBC . The Futon Critic . August 30 , 2006 . Retrieved November 1 , 2006 . Jump up ^ ``
Faith Hill to sing Sunday Night Football theme '' .
</item 16>

<item 17>
Regina Spektor
The title of the song `` Do n't Leave Me ( Ne Me Quitte Pas ) '' and the cover of What We Saw from the Cheap Seats was featured on the display of the 5th
generation iPod Touch in promotional content from Apple in late 2012 . `` Do n't Leave Me ( Ne Me Quitte Pas ) '' was used at the end of the episode `` Five
Miles From Yetzer Hara '' from the eighth season of Weeds . The Consequence of Sound website takes its name from the Spektor song , `` Consequence of Sounds ''
. `` All the Rowboats '' was featured on The CW 's Ringer in March 2012 . The song `` Your Honor '' was used in the Season 2 premiere of HBO 's series Girls on
January 13 , 2013 , and the song `` Laughing With '' was featured on BBC drama The Crash in March 2013 as well as in HBO 's The Leftovers in November 2015 .
Regina wrote and recorded `` You 've Got Time '' to be the theme song for the Netflix Original Series Orange is the New Black which premiered in 2013 .
</item 17>

<item 18>
Crazy Eyes (character)
( October 2 , 2013 ) . `` Spot the difference ! Orange Is The New Black star Taylor Schilling brings the real Piper Chapman as her red carpet date '' . Daily
Mail . Retrieved October 4 , 2014 . Jump up ^ Fitzgerald , Sean ( June 23 , 2014 ) . `` ' Orange is the New Black ' : Meet Crazy Eyes '' . Toronto Sun .
Retrieved October 23 , 2014 . Jump up ^ Leopold , Todd ( June 6 , 2014 ) . `` ' Orange is the New Black ' : Five things to expect from season 2 '' . CNN .
Retrieved September 6 , 2014 . Jump up ^ Hooton , Christopher ( June 4 , 2014 ) . `` Orange Is The New Black : Season 1 recap ahead of the new episodes '' . The
Independent . Retrieved September 6 , 2014 . Jump up ^ Schaefer , Megan ( June 3 , 2014 ) .
</item 18>

<item 19>
Sing (2016 American film)
Despite an interruption by Judith , Ash sings her original rock song `` Set It All Free . '' Mike returns to the show and sings Frank Sinatra 's `` My Way . ''
Meena finally overcomes her fears and sings Stevie Wonder 's `` Do n't You Worry ' bout a Thing , '' which literally brings down the house . The show becomes a
success and impresses Nana , who was in the audience . Nana buys the lot and the theater is rebuilt and reopened . Voice cast ( edit ) Matthew McConaughey ,
Reese Witherspoon , Scarlett Johansson , Tori Kelly , Taron Egerton , and Nick Kroll at the film 's premiere at the Toronto International Film Festival .
Matthew McConaughey as Buster Moon , an optimistic koala who plans to save his theater from closure by holding a singing competition . Reese Witherspoon as
Rosita , a pig who gave up her teenage music dreams to become a devoted wife to Norman , and mother to their 25 piglets . Seth MacFarlane as Mike , an arrogant
street musician mouse with a big Frank Sinatra-esque voice .
</item 19>

<item 20>
Crazy Eyes (character)
TV.com . Retrieved September 6 , 2014 . Jump up ^ Reed , Alex ( July 22 , 2014 ) . `` ' Orange Is the New Black ' Star Uzo Aduba on ' Crazy Eyes ' : ' People
Underestimate Her ' ( Video ) '' . The Wrap . Retrieved September 6 , 2014 . Jump up ^ Surette , Tim . `` Orange Is the New Black Season 2 Review , Part 2 (
Episodes 7 - 13 ) : Fight the Power '' . TV.com . Retrieved September 6 , 2014 . Jump up ^ Surette , Tim . `` Orange Is the New Black Season 2 Review , Part 1 (
Episodes 1 -- 6 ) : Conflict Over Community '' . TV.com . Retrieved September 6 , 2014 . Jump up ^
http://www.bustle.com/articles/90452-who-is-crazy-eyes-love-interest-on-orange-is-the-new-black-emily-althaus-character-has Jump up ^ Harnick , Chris ( June 18
, 2016 ) .
</item 20>
=== END ITEM id=5a83f8dd140f8a56 ===

=== ITEM id=d5821b8d385ee7ad ===
Gold sentences and facts:
Sentence 0: A Summer in the Cage is a 2007 documentary film about a man's experiences with bipolar disorder.
  Fact 0.0: A Summer in the Cage is a documentary film.
  Fact 0.1: A Summer in the Cage was released in 2007.
  Fact 0.2: A Summer in the Cage is about a man's experiences with bipolar disorder.
Sentence 1: American Hardcore: The History of American Punk Rock 1980-1986 is a documentary directed by Paul Rachman and written by Steven Blush.
  Fact 1.0: American Hardcore: The History of American Punk Rock 1980-1986 is a documentary.
  Fact 1.1: American Hardcore: The History of American Punk Rock 1980-1986 was directed by Paul Rachman.
  Fact 1.2: American Hardcore: The History of American Punk Rock 1980-1986 was written by Steven Blush.

Retrieved items:
<item 1>
Tender Fictions
Tender Fictions is a 1996 autobiographical documentary film directed by American experimental filmmaker Barbara Hammer.

 It is the second of a trilogy of documentary films that includes "Nitrate Kisses" and "History Lessons".

 Together, the three films are sometimes known as the "History trilogy".

 "Tender Fictions" details Hammer's life and her attempts to "construct" a self.

 The film was nominated for a prize at the 1996 Sundance Film Festival.
</item 1>

<item 2>
Cool and the Crazy
Cool and the Crazy is a 1994 American drama film written and directed by Ralph Bakshi and starring Jared Leto and Alicia Silverstone.

 The story revolves around an unhappily married couple in the late 1950s who both lead separate affairs.

 The film was Bakshi's first feature-length live-action film, being primarily known as a director of animated films which heavily utilize live-action sequences,
such as "Fritz the Cat", "Heavy Traffic", "Wizards", "American Pop" and "The Lord of the Rings".
</item 2>

<item 3>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 3>

<item 4>
Combat Zone Wrestling
Combat Zone Wrestling (CZW) is an American independent wrestling promotion.

 In 1999, John Zandig and five of his students, Ric Blade, T.C.K, Lobo, Nick Gage, and Justice Pain (along with trainer Jon Dahmer) began to run professional
wrestling shows in New Jersey and Delaware, showcasing a brand of hardcore wrestling dubbed as "ultraviolence".

 Ladders, tables, steel folding chairs, thumbtacks, barbed wire, weed whackers, light tubes, panes of glass, and fire are all common elements of "ultraviolent
wrestling" in CZW.

 The company filled a niche for hardcore wrestling fans that had been left open by the folding of Extreme Championship Wrestling (ECW).

 CZW established themselves as the leading American hardcore wrestling promotion at the ECW Arena with their "Cage of Death 3" show in 2001, the year ECW
folded.
</item 4>

<item 5>
Actuality film
The actuality film is a non-fiction film genre that, like the documentary film, uses footage of real events, places, and things, yet unlike the documentary is
not structured into a larger argument, picture of the phenomenon or coherent whole.

 In practice, actuality films preceded the emergence of the documentary.

 During the era of early cinema, actualities—usually lasting no more than a minute or two and usually assembled together into a program by an exhibitor—were
just as popular and prominent as their fictional counterparts.

 The line between "fact" and "fiction" was not so sharply drawn in early cinema as it would become after the documentary came to serve as the predominant
non-fiction filmmaking form.

 An actuality film is not like a newspaper article so much as it is like the still photograph that is published along with the article, with the major
difference being that it moves.

 Apart from the traveling actuality genre, actuality is one film genre that remains strongly related to still photography.
</item 5>

<item 6>
Heavy Traffic
Heavy Traffic is a 1973 American adult animated comedy-drama film written and directed by Ralph Bakshi.

 The film, which begins, ends, and occasionally combines with live-action, explores the often surreal fantasies of a young New York cartoonist named Michael
Corleone, using pinball imagery as a metaphor for inner-city life.

 "Heavy Traffic" was Bakshi and producer Steve Krantz's follow-up to the film "Fritz the Cat".

 Though producer Krantz made varied attempts to produce an R-rated film, "Heavy Traffic" was given an X rating by the MPAA.

 The film received positive reviews and is widely considered to be Bakshi's biggest critical success.
</item 6>

<item 7>
Midnite Movies
Midnite Movies is a line of B movies released first on VHS and later on DVD by MGM Home Entertainment.

 The line was begun by MGM in March 2001 following its acquisition of Orion Pictures, which bought out Filmways, the owner of American International Pictures.

 AIP had a library of B movies from the 1950s and 1960s that were science fiction, horror, and exploitation films.

 The "Midnite Movies" collection is primarily derived from the AIP library (including most of Roger Corman's and Vincent Price's horror movies) but also
included Hammer Film Productions, Amicus Productions, United Artists, and Empire International Pictures movies as well.

 The DVDs were first released as single films but most later releases would be double features on single double-sided discs.

 Sony Pictures Home Entertainment later became owners of the MGM library and continued the "Midnite Movies" line with distributor 20th Century Fox Home
Entertainment.

 All double feature titles released on the 20th Century Fox label were two-disc packages.

 By 2011, no new titles were forthcoming; the previous catalog titles slowly went out of print and the "Midnite Movies" website was taken down.
</item 7>

<item 8>
American Pie Presents: Band Camp
American Pie Presents: Band Camp (also known as American Pie: Band Camp) is a 2005 direct-to-DVD sex comedy film.

 It is the first installment in the "American Pie Presents" series and the fourth installment in the "American Pie" franchise.

 It was directed by Steve Rash and written by Brad Riddell.

 The film centers on Matt Stifler, younger brother of Steve Stifler.

 In this film, Matt is sent to the infamous band camp, where he is compelled to change his ways.
</item 8>

<item 9>
The Celluloid Closet
The Celluloid Closet is a 1995 American documentary film directed and written by Rob Epstein and Jeffrey Friedman.

 The film is based on Vito Russo's book of the same name first published in 1981 and on lecture and film clip presentations he gave in 1972–1982.

 Russo had researched the history of how motion pictures, especially Hollywood films, had portrayed gay, lesbian, bisexual and transgender characters.
</item 9>

<item 10>
Deadfall (1993 film)
Deadfall is a 1993 crime drama film directed by Christopher Coppola.

 Coppola co-wrote the script with Nick Vallelonga.

 The film stars Michael Biehn, Nicolas Cage, Charlie Sheen, James Coburn, and Peter Fonda.

 It is also the prime influence on the song 'Deadfall', written by the American hardcore punk band Snot.

 A prequel/sequel, "Arsenal", starring Nicolas Cage as his character Eddie King, was released in 2017.
</item 10>

<item 11>
Nicolas Cage
Nicolas Kim Coppola (born January 7, 1964), known professionally as Nicolas Cage, is an American actor, director and producer.

 During his early career, Cage starred in a variety of films such as "Valley Girl" (1983), "Racing with the Moon" (1984), "Birdy" (1984), "Peggy Sue Got
Married" (1986), "Raising Arizona" (1987), "Moonstruck" (1987), "Vampire's Kiss" (1989), "Wild at Heart" (1990), "Fire Birds" (1990), "Honeymoon in Vegas"
(1992), and "Red Rock West" (1993).
</item 11>

<item 12>
All Ages: The Boston Hardcore Film
All Ages: The Boston Hardcore Film, a Gallery East Production in association with Stone Films/NYC, is a documentary directed by Drew Stone, which had its world
premier at the Independent Film Festival of Boston on April 27, 2012.

 The film features interviews, archival footage and the music of Boston’s early hardcore bands including Deep Wound, DYS, Gang Green, Impact Unit, Jerry's Kids,
Negative FX, SS Decontrol, The Freeze and The F.U.'s.

 Also featured in the film are interviews with renowned author Michael Patrick MacDonald ("Easter Rising", "All Souls"), Actress Christine Elise McCarthy,
Advertising Executive Jonathan Anastas, Thrasher Magazine Editor Jake Phelps, "American Hardcore" Director Paul Rachman, and Newbury Comics owner Michael
Dreese.

 "All Ages" has been released on DVD with numerous extras and director's commentary.
</item 12>

<item 13>
Anatomy (film)
Anatomy (German: "Anatomie" ) is a 2000 German horror film written and directed by Stefan Ruzowitzky that stars Franka Potente.

 A sequel, "Anatomy 2" ("Anatomie 2") was released in 2003.

 The film was a box-office success in Germany, and Columbia Pictures released the film's English-dubbed version in the United States theatrically.
</item 13>

<item 14>
Hellfest (American music festival)
Hellfest was an American hardcore punk festival.

 Named for the intense summer heat at the show, the festival originally began featuring hardcore bands before crossing into several genres later on.

 Hellfest was known for its fan-friendly atmosphere, (including a lack of barriers, providing easy access to the stage for stage diving) and for its high
social-awareness, focusing on such causes as animal rights, with many attendees following the straight edge and/or vegan lifestyle.

 It continued as an annual event until it was cancelled in 2005.

 After its cancellation less than thirty-six hours before doors were scheduled to open on the festival's ninth year, some fans, unhappy with the inadequate
processing of refunds, filed small claims court lawsuits against promoter Keith Allen.
</item 14>

<item 15>
Punk's Not Dead (2007 film)
Punk's Not Dead is a 2007 documentary film directed by Susan Dynner, an American hardcore punk fan.

 The film claims to infiltrate American clubs, malls, recording studios, etc. where it sets out to claim hardcore punk and pop punk music is "thriving" from an
American perspective.

 Its content features performances largely from 1980s hardcore bands and MTV skate punk and pop punk/rock acts.

 It also includes various interviews and behind-the-scenes footage with the bands, labels and fans.
</item 15>

<item 16>
A Summer in the Cage
A Summer in the Cage is a 2007 documentary film about a man's experiences with bipolar disorder.

 The film follows the filmmaker's friend Sam and features an interview with mental health scholar Kay Redfield Jamison.

 It was directed by Benjamin Selkow.

 The documentary debuted on the Sundance Channel in 2007.
</item 16>

<item 17>
Film genre
A film genre is a motion picture category based on similarities in either the narrative elements or the emotional response to the film (namely, serious, comic,
etc.).

 Most theories of film genre are borrowed from literary genre criticism.

 The basic genres include fiction and documentary, from which subgenres have emerged, such as docufiction and docudrama.

 Other subgenres include the courtroom and trial-focused drama known as the legal drama.

 Types of fiction which may seem unrelated can also be combined to form hybrid subgenres, such as the melding of horror and comedy in the "Evil Dead" films.

 Other popular combinations are the romantic comedy and the action comedy film.
</item 17>

<item 18>
American Hardcore (film)
American Hardcore: The History of American Punk Rock 1980-1986 is a documentary directed by Paul Rachman and written by Steven Blush.

 It is based on the book "" also written by Blush.

 It was released on September 22, 2006 on a limited basis.

 The film features some early pioneers of the hardcore punk music scene including Bad Brains, Black Flag, D.O.A., Minor Threat, Minutemen, SSD, and others.

 It was released on DVD by Sony Pictures Home Entertainment on February 20, 2007.
</item 18>

<item 19>
I Against I
I Against I is the third studio album by the American hardcore punk band Bad Brains.

 It was released in November 1986 through SST Records with the catalog number SST 065.

 The best-selling album in the band's catalog, "I Against I" is a critically acclaimed album that mixes American hardcore punk with funk, soul, reggae and heavy
metal.

 It is also included in the book "1001 Albums You Must Hear Before You Die".

 The album featured an MTV video for the title track directed by Paul Rachman who later went on to direct the documentary feature film "American Hardcore".
</item 19>

<item 20>
Hardcore (1979 film)
Hardcore is a 1979 American crime drama film written and directed by Paul Schrader and starring George C. Scott, Peter Boyle and Season Hubley.

 The story concerns a father searching for his daughter, who has vanished only to appear in a pornographic film.

 Writer-director Schrader had previously written the screenplay for Martin Scorsese's "Taxi Driver", and both films share a theme of exploring an unseen
subculture.
</item 20>
=== END ITEM id=d5821b8d385ee7ad ===
