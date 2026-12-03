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

=== ITEM id=327abbc5d521cba0 ===
Gold sentences and facts:
Sentence 0: Mach bands is an optical illusion named after the physicist Ernst Mach. It exaggerates the contrast between edges of the slightly differing shades of gray, as soon as they contact one another, by triggering edge-detection in the human visual system.
  Fact 0.0: Mach bands is an optical illusion.
  Fact 0.1: Mach bands is named after the physicist Ernst Mach.
  Fact 0.2: Mach bands exaggerates the contrast between edges of slightly differing shades of gray.
  Fact 0.3: The contrast between edges of slightly differing shades of gray is exaggerated as soon as they contact one another.
  Fact 0.4: Mach bands exaggerates contrast by triggering edge-detection in the human visual system.
Sentence 1: He studied mathematics and physics at the Charles University in Prague, and after graduating he became an assistant to professor Ernst Mach. After obtaining his doctorate in Prague in 1873/1874 he came to Zagreb (at the time also part of Austria-Hungary) and founded the Physics Cabinet at the Faculty of Philosophy in 1875.
  Fact 1.0: The subject of this sentence studied mathematics and physics at the Charles University in Prague.
  Fact 1.1: The subject of this sentence became an assistant to professor Ernst Mach after graduating.
  Fact 1.2: The subject obtained a doctorate in Prague in 1873/1874.
  Fact 1.3: The subject came to Zagreb after obtaining the doctorate.
  Fact 1.4: Zagreb was at the time also part of Austria-Hungary.
  Fact 1.5: The subject founded the Physics Cabinet at the Faculty of Philosophy in 1875.

Retrieved items:
<item 1>
Friedrich Hayek
At the University of Vienna, Hayek earned doctorates in law and political science in 1921 and 1923 respectively; and he also studied philosophy, psychology, and
economics. For a short time, when the University of Vienna closed, Hayek studied in Constantin von Monakow's Institute of Brain Anatomy, where Hayek spent much
of his time staining brain cells. Hayek's time in Monakow's lab, and his deep interest in the work of Ernst Mach, inspired Hayek's first intellectual project,
eventually published as The Sensory Order (1952). It located connective learning at the physical and neurological levels, rejecting the "sense data"
associationism of the empiricists and logical positivists. Hayek presented his work to the private seminar he had created with Herbert Furth called the
Geistkreis.
</item 1>

<item 2>
Josef Mach
Josef Mach (25 February 1909 in Prostějov – 7 July 1987 in Prague) was a Czech actor, screenwriter and film director.
</item 2>

<item 3>
Mach number
The Mach number is named after Austrian physicist and philosopher Ernst Mach, and is a designation proposed by aeronautical engineer Jakob Ackeret. As the Mach
number is a dimensionless quantity rather than a unit of measure, with Mach, the number comes "after" the unit; the second Mach number is "Mach2" instead of
"2Mach" (or Machs). This is somewhat reminiscent of the early modern ocean sounding unit "mark" (a synonym for fathom), which was also unit-first, and may have
influenced the use of the term Mach. In the decade preceding faster-than-sound human flight, aeronautical engineers referred to the speed of sound as "Mach's
number", never "Mach 1".
</item 3>

<item 4>
Vinko Dvořák
He studied mathematics and physics at the Charles University in Prague, and after graduating he became an assistant to professor Ernst Mach. After obtaining his
doctorate in Prague in 1873/1874 he came to Zagreb (at the time also part of Austria-Hungary) and founded the Physics Cabinet at the Faculty of Philosophy in
1875.
</item 4>

<item 5>
Karl Popper
He worked in street construction for a short amount of time, but was unable to cope with the heavy labour. Continuing to attend university as a guest student,
he started an apprenticeship as cabinetmaker, which he completed as a journeyman. He was dreaming at that time of starting a daycare facility for children, for
which he assumed the ability to make furniture might be useful. After that he did voluntary service in one of psychoanalyst Alfred Adler's clinics for children.
In 1922, he did his matura by way of a second chance education and finally joined the University as an ordinary student. He completed his examination as an
elementary teacher in 1924 and started working at an after-school care club for socially endangered children. In 1925, he went to the newly founded
Pädagogisches Institut and continued studying philosophy and psychology. Around that time he started courting Josefine Anna Henninger, who later became his
wife.
</item 5>

<item 6>
Peter Strudel
In 1726, however, a re-establishment took place through Jakob van Schuppen as "K.k. Hofacademie of the painters, sculptor and architecture", which still exists.
Peter Strudel is considered as a founder of the oldest art academy of central Europe, the Academy of Fine Arts Vienna. One year before the death of Strudel, the
"Strudelhof" included a plague house, where those afflicted by the epidemic were treated and quarantined.
</item 6>

<item 7>
Mach bands
Mach bands is an optical illusion named after the physicist Ernst Mach. It exaggerates the contrast between edges of the slightly differing shades of gray, as
soon as they contact one another, by triggering edge-detection in the human visual system.
</item 7>

<item 8>
Mach's principle
In theoretical physics, particularly in discussions of , Mach's principle (or Mach's conjecture) is the name given by Einstein to an imprecise hypothesis often
credited to the physicist and philosopher Ernst Mach. The idea is that the existence of absolute rotation (the distinction of local inertial frames vs. rotating
reference frames) is determined by the large-scale distribution of matter, as exemplified by this anecdote:
</item 8>

<item 9>
Matej Sternen
Sternen was born in Verd, now part of the Carniolan municipality of Vrhnika, then part of the Austro-Hungarian Empire. He attended the secondary school in Krško
and attended technical school in Graz between 1888 and 1891. After finishing the school in Graz, he enrolled at the Academy of Fine Arts in Vienna. In 1897 he
left Vienna for Munich, where he studied at Anton Ažbe's private art school. He lived and worked in the Bavarian capital until Ažbe's death in 1905.
</item 9>

<item 10>
Friedrich Hayek
During Hayek's years at the University of Vienna, Carl Menger's work on the explanatory strategy of social science and Friedrich von Wieser's commanding
presence in the classroom left a lasting influence on him. Upon the completion of his examinations, Hayek was hired by Ludwig von Mises on the recommendation of
Wieser as a specialist for the Austrian government working on the legal and economic details of the Treaty of Saint Germain. Between 1923 and 1924 Hayek worked
as a research assistant to Prof. Jeremiah Jenks of New York University, compiling macroeconomic data on the American economy and the operations of the US
Federal Reserve.
</item 10>
=== END ITEM id=327abbc5d521cba0 ===

=== ITEM id=b3f56360f0b6d1c2 ===
Gold sentences and facts:
Sentence 0: Tre straniere a Roma, also known as "Three Strangers in Rome", is a 1958 Italian romantic comedy film directed by Claudio Gora starring Claudia Cardinale. The film was one of the very first movies with Claudia Cardinale in a leading role.
  Fact 0.0: Tre straniere a Roma, also known as 'Three Strangers in Rome', is a 1958 Italian romantic comedy film.
  Fact 0.1: Tre straniere a Roma was directed by Claudio Gora.
  Fact 0.2: Tre straniere a Roma stars Claudia Cardinale.
  Fact 0.3: Tre straniere a Roma was one of the very first movies with Claudia Cardinale in a leading role.
Sentence 1: Claudia Cardinale was born Claude Joséphine Rose Cardinale in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia, on 15 April 1938. Her mother, Yolande Greco, was born in Tunisia to Sicilian emigrants from Trapani. Her maternal grandparents had a small shipbuilding firm in Trapani, but later settled in La Goulette, where a large Italian community existed. Her father, Francesco Cardinale, was a railway worker, born in Gela, Sicily. Her native languages were French, Tunisian Arabic, and the Sicilian language of her parents. She did not learn to speak Italian until she had already begun to be cast for Italian films.
  Fact 1.0: Claudia Cardinale was born Claude Joséphine Rose Cardinale.
  Fact 1.1: Claudia Cardinale was born in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia.
  Fact 1.2: Claudia Cardinale was born on 15 April 1938.
  Fact 1.3: Claudia Cardinale's mother, Yolande Greco, was born in Tunisia.
  Fact 1.4: Yolande Greco was born to Sicilian emigrants from Trapani.
  Fact 1.5: Claudia Cardinale's maternal grandparents had a small shipbuilding firm in Trapani.
  Fact 1.6: Claudia Cardinale's maternal grandparents later settled in La Goulette, where a large Italian community existed.
  Fact 1.7: Claudia Cardinale's father, Francesco Cardinale, was a railway worker.
  Fact 1.8: Francesco Cardinale was born in Gela, Sicily.
  Fact 1.9: Claudia Cardinale's native languages were French, Tunisian Arabic, and the Sicilian language of her parents.
  Fact 1.10: Claudia Cardinale did not learn to speak Italian until she had already begun to be cast for Italian films.

Retrieved items:
<item 1>
Seven Slaves Against the World
Seven Slaves Against the World (Italian: "Gli schiavi più forti del mondo"; also known as Seven Slaves Against Rome) is a 1964 Italian sword-and-sandal
adventure film, directed by Michele Lupo, produced by Elio Scardamaglia, written by Lupo and Roberto Gianviti and starring Roger Browne, Gordon Mitchell and
Arnaldo Fabrizio. First released in Italy in 1964, it premiered in New York City, United States on August 18, 1965.
</item 1>

<item 2>
Three Coins in the Fountain (film)
Upon its theatrical release, the film received generally positive reviews, particularly for its color and CinemaScope wide - screen cinematography of Italian
filming locations. In his review in The New York Times, Bosley Crowther wrote, ``Three Coins in the Fountain is quite clearly a film in which the locale comes
first. However, the nonsense of its fable tumbles nicely within the picture frame. ''Crowther underscored the film's visual appeal to the audiences of his time.
</item 2>

<item 3>
The Bronx
Mid-20th century movies set in the Bronx portrayed densely settled, working-class, urban culture. Hollywood films such as From This Day Forward (1946), set in
Highbridge, occasionally delved into Bronx life. Paddy Chayefsky's Academy Award-winning Marty was the most notable examination of working class Bronx life was
also explored by Chayefsky in his 1956 film The Catered Affair, and in the 1993 Robert De Niro/Chazz Palminteri film, A Bronx Tale, Spike Lee's 1999 movie
Summer of Sam, centered in an Italian-American Bronx community, 1994's I Like It Like That that takes place in the predominantly Puerto Rican neighborhood of
the South Bronx, and Doughboys, the story of two Italian-American brothers in danger of losing their bakery thanks to one brother's gambling debts.
</item 3>

<item 4>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle (2004 -- 2012), Lila West in the Showtime
series Dexter (2007), Gaia in the Starz miniseries Spartacus: Gods of the Arena (2011), Olivia Charles in The CW series Ringer (2011 -- 2012), Helena G. Wells
in the Syfy series Warehouse 13 (2010 -- 2014), Stahma Tarr in the Syfy series Defiance (2013 -- 2015), Fiona / the Black Fairy in the ABC series Once Upon a
Time (2016 -- 2017) and Antoinette in the CW series The Originals (2018).
</item 4>

<item 5>
The Tattooed Stranger
The Tattooed Stranger is a 1950 American crime film noir shot on location in New York City, directed by Edward Montagne, and starring John Miles, Patricia Barry
(listed as Patricia White in the credits), Walter Kinsella and Frank Tweddell. The picture was one of the first films featuring Jack Lord, who went on to star
in the television series "Hawaii Five-O". It was John Miles' final film appearance.
</item 5>

<item 6>
Jacob Berger
After studying at the Tisch School of the Arts at New York University and a first short film titled "A Name for Her Desire", Jacob Berger filmed his first
full-length motion picture, "Angels", in Barcelona, with Steve Weber, Belinda Becker, Féodor Atkine and Angela Molina. The film was presented for official
competition at the Berlin International Film Festival in 1990.
</item 6>

<item 7>
Between Miracles
Between Miracles () is a 1971 Italian commedia all'italiana film written and directed by Italian actor Nino Manfredi, in his debut as feature film director.
</item 7>

<item 8>
Mezzanotte d'amore
Mezzanotte d'amore (Italian for "Midnight of love") is a 1970 Italian musicarello film directed by Ettore Maria Fizzarotti and starring Al Bano and Romina
Power. It is the sequel of "Il suo nome è Donna Rosa".
</item 8>

<item 9>
Trotta (film)
Trotta is a 1971 West German film directed by Johannes Schaaf. It is based on the 1938 novel "Die Kapuzinergruft" ("The Emperor's Tomb") by Austrian author
Joseph Roth. It was chosen as West Germany's official submission to the 45th Academy Awards for Best Foreign Language Film, but did not manage to receive a
nomination. It was also entered into the 1972 Cannes Film Festival.
</item 9>

<item 10>
History of Rome
After 650 BC, the Etruscans became dominant in Italy and expanded into north - central Italy. Roman tradition claimed that Rome had been under the control of
seven kings from 753 to 509 BC beginning with the mythical Romulus who was said to have founded the city of Rome along with his brother Remus. The last three
kings were said to be Etruscan (at least partially) -- namely Tarquinius Priscus, Servius Tullius and Tarquinius Superbus. (Priscus is said by the ancient
literary sources to be the son of a Greek refugee and an Etruscan mother.) Their names refer to the Etruscan town of Tarquinia.
</item 10>

<item 11>
Locate Triulzi railway station
Locate Triulzi railway station is a railway station in Italy. Located on the Milan–Genoa railway, it serves the municipality of Locate di Triulzi.
</item 11>

<item 12>
Le pillole di Ercole
When "Le pillole di Ercole" was first released in Italy in 1960 the Committee for the Theatrical Review of the Italian Ministry of Cultural Heritage and
Activities rated it as VM16: not suitable for children under 16. In addition, the committee imposed the modification of the following scenes: 1) the scene in
which Manfredi and Koscina hug each other on the bed will be shortened; 2) the scene in which Manfredi makes a house call to Valerie (reel 4); 3) the lines in
which De Sica says "...I know, when I am with a woman..." until "...a hay barn" must be deleted. Document N° 32710 signed on 3 September 1960 by Minister Renzo
Helfer.
</item 12>

<item 13>
Three Strangers in Rome
Tre straniere a Roma, also known as "Three Strangers in Rome", is a 1958 Italian romantic comedy film directed by Claudio Gora starring Claudia Cardinale. The
film was one of the very first movies with Claudia Cardinale in a leading role.
</item 13>

<item 14>
Marina Giordana
Marina began her acting career with a role in the Italian comedy "Che notte quella notte!" (1976) and the little-known film "Quella strana voglia d'amare"
(1977) but her best-known film is the gritty crime thriller "La belva col mitra" (a.k.a. "The Beast With a Gun") from 1977, starring Helmut Berger and Marisa
Mell.
</item 14>

<item 15>
After Hours (film)
After Hours is a 1985 American black comedy film directed by Martin Scorsese, written by Joseph Minion, and starring Griffin Dunne with an ensemble cast. The
film follows Paul Hackett, portrayed by Dunne, as he experiences a series of misadventures while making his way home from New York City's SoHo district during
the night.
</item 15>

<item 16>
Marnie (film)
Margaret ``Marnie ''Edgar (Tippi Hedren) steals $10,000 from her employer's company safe and flees. She had used her charms on Sidney Strutt (Martin Gabel), a
tax consultant, to get a clerical job without references. After changing her appearance and identity, she makes a quick trip to a horse stable in Virginia,
where she keeps a horse named Forio, and then to Baltimore for a surprise visit to her mother, Bernice (Louise Latham). Though Bernice seems to care more for a
young neighbor named Jessie than she does for her own daughter, Marnie gives her money.
</item 16>

<item 17>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 17>

<item 18>
Lorenzo Baraldi
Lorenzo Baraldi studied at the faculty of set design of the "Istituto d'Arte Paolo Toschi" in Parma, Italy, and attended the set decoration classes of the
Accademia di Belle Arti di Brera in Milan. He taught set decoration at the Accademia di Belle Arti in Viterbo from 1993 to 1995, at the "Centro Sperimentale di
Cinematografia" from 1994 to 1995, at the "Accademia di Costume e Moda" in Rome from 1995 to 1998, at the "Associazione Scenografi Costumisti e Arredatori" from
1998 to 1999, at the "Istituto Europeo di Design" (I.E.D.) during the academic year 2005–2006, and in the Campus for arts student of the "Sannio Film Festival"
in the years 2008 and 2009. He made a series of lectures on scenography and scenotechnics at the "Istituto d'Arte Paolo Toschi" in Parma in winter 1996 and in
2000–2001.
</item 18>

<item 19>
Malta Story
Malta Story is a 1953 British war film, directed by Brian Desmond Hurst, which is based on the heroic air defence of Malta during the Siege of Malta in the
Second World War. The film uses real and unique footage of the locations at which the battles were fought and includes a love story between a RAF pilot and a
Maltese woman, as well as the anticipated execution of her brother, caught as an Italian spy. The character of "Peter Ross" is loosely based on Adrian
Warburton.
</item 19>

<item 20>
Strangers No More
Strangers No More is a 2010 short documentary film about a school in Tel Aviv, Israel, where children from 48 different countries and diverse backgrounds come
together to learn. The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel—some with government
authorization and others undocumented.
</item 20>

<item 21>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 21>

<item 22>
Roman (given name)
Roman is a male first name. It has distant origins dating back to the Roman Empire and the Latin language. It comes from the Latin word ``romanus '', which
means`` of Rome''. In this initial sense, the title ``Roman ''means`` a citizen of the Roman Empire'', a man of Roman (or Byzantine) culture, Latin or Greek.
The name day festival for Roman may take place on different days depending on the country.
</item 22>

<item 23>
Random Hearts
Random Hearts is a 1999 American romantic drama film directed by Sydney Pollack and starring Harrison Ford and Kristin Scott Thomas. Based on the 1984 novel of
the same name by Warren Adler, the film is about a police officer and a Congresswoman who discover that their spouses were having an affair prior to being
killed in an air disaster.
</item 23>

<item 24>
Robert M. Young (director)
Robert Milton Young, usually known as Robert M. Young (born November 22, 1924 in New York City, New York), is an American multi-award-winning screenwriter,
director, cinematographer and producer. In 1985 he was a member of the jury at the 14th Moscow International Film Festival. He has frequently cast Edward James
Olmos in his movies, directing him in "Alambrista!" (1977), "The Ballad of Gregorio Cortez" (1982), "Saving Grace" (1986), "Triumph of the Spirit" (1989),
"Talent for the Game" (1991), "Roosters" (1993), "Slave of Dreams" (1995) and "Caught" (1996). He produced Olmos's directorial debut, "American Me" (1992).
</item 24>

<item 25>
Pitch Perfect 3
The Bellas are left in disgrace after the incident with no hopes of winning the competition until Stacie calls the girls to inform she has given birth to a baby
girl and named her Bella. This motivates the Bellas to just perform their hearts out without trying to win. Back at the USO competition, the Bellas perform
tremendously to adoring crowds through different performances, repairing their reputation and chances to win in the process. Fergus is accepted by Amy, who
believes he came to one of their performances to see her. He accidentally reveals that he has not seen her perform at all, while confessing that he is only
trying to acquire an offshore account Amy's mother set up which contains US $180 million. After Amy shuts out Fergus again, Chicago and Zeke escort her away
from her father, who swears revenge on her. Meanwhile, only Beca is asked personally by DJ Khaled to open for him, disregarding the other Bellas. Beca politely
declines the offer and leaves to her room. Later, the Bellas are taken away by a Frenchman in a dark grey van out onto a yacht in a nearby harbor.
</item 25>

<item 26>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 26>

<item 27>
Rio (song)
Director Russell Mulcahy filmed the vivid music video for ``Rio '', which featured iconic images of the band in Antony Price suits, singing and playing around
on a yacht speeding over the crystal blue Caribbean Sea. Short segments show band members trying to live out their assorted daydreams, only to be teased,
tormented, and made fools of by a body - painted vixen Reema Ruspoli.
</item 27>

<item 28>
Love Ranch
Love Ranch is a 2010 American drama film directed by Taylor Hackford and starring Helen Mirren, Joe Pesci, Sergio Peris-Mencheta, Gina Gershon and Bryan
Cranston. It was written by .
</item 28>

<item 29>
Juliet of the Spirits
Juliet of the Spirits () is a 1965 Italian-French fantasy comedy-drama film directed by Federico Fellini and starring Giulietta Masina, Sandra Milo, Mario Pisu,
Valentina Cortese, and Valeska Gert. The film is about the visions, memories, and mysticism of a middle-aged woman that help her find the strength to leave her
philandering husband. The film uses "caricatural types and dream situations to represent a psychic landscape." It was Fellini's first feature-length color film,
but followed his use of color in "The Temptation of Doctor Antonio" episode in the portmanteau film "Boccaccio '70" (1962). "Juliet of the Spirits" won a Golden
Globe Award for Best Foreign Language Film in 1966.
</item 29>

<item 30>
Strange Planet
Strange Planet is a 1999 Australian comedy directed by Emma-Kate Croghan and starring Claudia Karvan. It was Croghan's follow up to "Love and Other
Catastrophes" and used many of the same cast and crew.
</item 30>

<item 31>
Separate Lies
Separate Lies is a 2005 British drama film directed by Julian Fellowes, who also wrote the screenplay, updating the 1951 novel "A Way Through the Wood" by Nigel
Balchin, which had already been turned into a stage play under the title "Waiting for Gillian" in 1957. The film stars Tom Wilkinson, Emily Watson and Rupert
Everett. "Separate Lies" marked the directorial debut of Julian Fellowes, who had worked mostly as an actor and won an Academy Award with his screenplay for
Robert Altman's "Gosford Park".
</item 31>

<item 32>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 32>

<item 33>
13 Hours by Air
13 Hours by Air (also known as 20 Hours by Air) is a 1936 drama film made by Paramount Pictures and directed by Mitchell Leisen. The film stars Fred MacMurray
and Joan Bennett. The screenplay was written by Kenyon Nicholson and Bogart Rogers, based on story "Wild Wings" by Bogart Rogers and Frank Mitchell Dazey. "13
Hours by Air" was also the forerunner of the disaster film, a genre featuring a complex, heavily character-driven ensemble cast film, exploring the personal
dramas and interactions that develop among the passengers and crew as they deal with a deadly onboard emergency.
</item 33>

<item 34>
Trevi Fountain
The Trevi Fountain () is a fountain in the Trevi district in Rome, Italy, designed by Italian architect Nicola Salvi and completed by Giuseppe Pannini and
several others. Standing high and wide, it is the largest Baroque fountain in the city and the most famous fountain in the world. The fountain has appeared in
several notable films, including "Roman Holiday", Federico Fellini's "La Dolce Vita", the eponymous "Three Coins in the Fountain", "The Lizzie McGuire Movie",
and "Sabrina Goes to Rome".
</item 34>

<item 35>
Iron Man 3
Iron Man 3 (stylized onscreen as Iron Man Three) is a 2013 American superhero film based on the Marvel Comics character Iron Man, produced by Marvel Studios and
distributed by Walt Disney Studios Motion Pictures. It is the sequel to 2008's Iron Man and 2010's Iron Man 2, and the seventh film in the Marvel Cinematic
Universe (MCU). The film was directed by Shane Black from a screenplay he co-wrote with Drew Pearce, and stars Robert Downey Jr. as Tony Stark / Iron Man,
alongside Gwyneth Paltrow, Don Cheadle, Guy Pearce, Rebecca Hall, Stephanie Szostak, James Badge Dale, Jon Favreau, and Ben Kingsley. In Iron Man 3, Tony Stark
deals with posttraumatic stress disorder caused by the events of The Avengers, while investigating a string of terrorist attacks led by the mysterious Mandarin,
and comes into a conflict with an old enemy: Aldrich Killian.
</item 35>

<item 36>
Beautiful Trio
Beautiful Trio (大女人·小女人) is a Chinese language drama broadcast on Singapore's largest television network, MediaCorp TV Channel 8. The show was filmed in 2003
but broadcast in 2004. It stars Huang Biren , Ivy Lee , Stella Huang & Zhang Yaodong as the casts of the series.
</item 36>

<item 37>
The Book of Eli
Denzel Washington as Eli Gary Oldman as Carnegie Mila Kunis as Solara Ray Stevenson as Redridge Jennifer Beals as Claudia Evan Jones as Martz Joe Pingue as Hoyt
Frances de la Tour as Martha Michael Gambon as George Tom Waits as Engineer Chris Browning as Hijack Leader Malcolm McDowell as Lombardi (uncredited)
</item 37>

<item 38>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 38>

<item 39>
Path of Hope
Path of Hope () is a 1950 Italian language drama film directed by Pietro Germi that belongs to the Italian neorealism film movement. It is based on Nino Di
Maria's novel "Cuori negli abissi". Federico Fellini co-wrote the script.
</item 39>

<item 40>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 40>

<item 41>
Love and War in the Apennines
Love and War in the Apennines is a 1971 Second World War memoir (with some changes of names and people and places, and some composite characters) by Eric Newby.
It was dramatised as the 2001 film "In Love and War" starring Callum Blue and Barbora Bobuľová.
</item 41>

<item 42>
Leaving Las Vegas
Leaving Las Vegas is a 1995 American romantic drama film written and directed by Mike Figgis and based on the semi-autobiographical novel of the same name by
John O'Brien. Nicolas Cage stars as a suicidal alcoholic in Los Angeles who, divorced and recently fired, has decided to move to Las Vegas and drink himself to
death. He loads a supply of liquor and beer into his BMW and gets drunk as he drives from Los Angeles to Nevada. Once there, he develops a romantic relationship
with a pretty but hardened prostitute played by Elisabeth Shue, which forms the center of the film. O'Brien died by suicide after signing away the film rights
to the novel.
</item 42>

<item 43>
Nino Rota
Giovanni ``Nino ''Rota (3 December 1911 -- 10 April 1979) was an Italian composer, pianist, conductor and academic who is best known for his film scores,
notably for the films of Federico Fellini and Luchino Visconti. He also composed the music for two of Franco Zeffirelli's Shakespeare films, and for the first
two films of Francis Ford Coppola's Godfather trilogy, receiving the Academy Award for Best Original Score for The Godfather Part II (1974).
</item 43>

<item 44>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 44>

<item 45>
Third Watch
The show was set and taped in New York City, and with an ensemble cast of characters, the storylines centered on the lives of police officers of the New York
City Police Department (NYPD) and the firefighters and paramedics of the New York City Fire Department (FDNY), all working the same fictional precinct during
the 3 pm to 11 pm shift – the 'third watch'.
</item 45>

<item 46>
Jason and the Argonauts (1963 film)
Men from all over Greece compete for the honor. Because their ship is named the Argo after her builder, Argus (Laurence Naismith), the crew are dubbed the
Argonauts. Among them are Hercules (Nigel Green), Hylas (John Cairney), and Acastus (Gary Raymond), the son of Pelias, sent by his father to sabotage the
voyage.
</item 46>

<item 47>
Will Our Heroes Be Able to Find Their Friend Who Has Mysteriously Disappeared in Africa?
Riusciranno i nostri eroi a ritrovare l'amico misteriosamente scomparso in Africa?, internationally released as Will Our Heroes Be Able to Find Their Friend Who
Has Mysteriously Disappeared in Africa?, is a 1968 Italian comedy film directed by Ettore Scola. Production of the film started in 1965, with the working title
"Mister Sabatini, suppongo" ("Mister Sabatini, I suppose"). It inaugurated in Italy a brief vogue of kilometric titles.
</item 47>

<item 48>
History of Rome
At the peak of Roman imperial power in the 2nd century, the population of the city numbered about a million people, a size that it never attained again until
its becoming the capital of the Republic of Italy in 1946; close to three percent of the population of the empire lived within its limits. Following the Crisis
of the Third Century and the transfer of the imperial capital to Constantinople in AD 330, Rome entered a period of gradual decline.
</item 48>

<item 49>
Beginners
"Beginners" premiered at the 2010 Toronto International Film Festival, where the "Los Angeles Times" heralded it as a "heady, heartfelt film" with a cast who
have "a strong sense of responsibility to their real-world counterparts". Christopher Plummer received numerous accolades, including the 2011 Academy Award for
Best Supporting Actor, for his performance.
</item 49>

<item 50>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 50>
=== END ITEM id=b3f56360f0b6d1c2 ===
