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

=== ITEM id=538b7481ef975248 ===
Gold sentences and facts:
Sentence 0: The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
  Fact 0.0: The Messenger is a 2002 novel by Markus Zusak.
  Fact 0.1: The Messenger won the 2003 Children's Book Council of Australia Book of the Year Award.
Sentence 1: The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
  Fact 1.0: The Book Thief is a 2013 World War II war drama film.
  Fact 1.1: The Book Thief film was directed by Brian Percival.
  Fact 1.2: The Book Thief film stars Geoffrey Rush, Emily Watson, and Sophie Nélisse.
  Fact 1.3: The Book Thief film is based on the 2005 novel The Book Thief by Markus Zusak.
  Fact 1.4: The Book Thief film was adapted by Michael Petroni.
  Fact 1.5: The Book Thief film is about a young girl living with her adoptive German family during the Nazi era.
  Fact 1.6: The young girl is taught to read by her kind-hearted foster father.
  Fact 1.7: The young girl begins 'borrowing' books and sharing them with the Jewish refugee being sheltered by her foster parents in their home.
  Fact 1.8: The Book Thief film features a musical score by Oscar-winning composer John Williams.
Sentence 2: In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last months of her life; she died in November that year. After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back again to the United Kingdom in 1986, settling in Kenley, Surrey.
  Fact 2.0: In 1937, Popper finally got a position that allowed him to emigrate to New Zealand.
  Fact 2.1: Popper became lecturer in philosophy at Canterbury University College of the University of New Zealand in Christchurch.
  Fact 2.2: Popper wrote his influential work The Open Society and its Enemies at Canterbury University College.
  Fact 2.3: In Dunedin, Popper met Professor of Physiology John Carew Eccles.
  Fact 2.4: Popper formed a lifelong friendship with John Carew Eccles.
  Fact 2.5: In 1946, after the Second World War, Popper moved to the United Kingdom to become reader in logic and scientific method at the London School of Economics.
  Fact 2.6: In 1949, Popper was appointed professor of logic and scientific method at the University of London.
  Fact 2.7: Popper was president of the Aristotelian Society from 1958 to 1959.
  Fact 2.8: Popper retired from academic life in 1969.
  Fact 2.9: Popper remained intellectually active for the rest of his life.
  Fact 2.10: In 1985, Popper returned to Austria so that his wife could have her relatives around her during the last months of her life.
  Fact 2.11: Popper's wife died in November 1985.
  Fact 2.12: After the Ludwig Boltzmann Gesellschaft failed to establish him as director of a newly founded branch researching the philosophy of science, Popper went back to the United Kingdom in 1986.
  Fact 2.13: Popper settled in Kenley, Surrey, in 1986.
Sentence 3: Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not participate in the 1952 Games.
  Fact 3.0: Thirty nations sent competitors, which was the highest number of participants at a Winter Games.
  Fact 3.1: New Zealand and Portugal took part in the Winter Olympic Games for the first time.
  Fact 3.2: Australia, Germany, and Japan returned after a 16-year absence.
  Fact 3.3: South Korea, Liechtenstein, and Turkey competed in 1948.
  Fact 3.4: South Korea, Liechtenstein, and Turkey did not participate in the 1952 Games.

Retrieved items:
<item 1>
Karl Popper
He worked in street construction for a short amount of time, but was unable to cope with the heavy labour. Continuing to attend university as a guest student,
he started an apprenticeship as cabinetmaker, which he completed as a journeyman. He was dreaming at that time of starting a daycare facility for children, for
which he assumed the ability to make furniture might be useful. After that he did voluntary service in one of psychoanalyst Alfred Adler's clinics for children.
In 1922, he did his matura by way of a second chance education and finally joined the University as an ordinary student. He completed his examination as an
elementary teacher in 1924 and started working at an after-school care club for socially endangered children. In 1925, he went to the newly founded
Pädagogisches Institut and continued studying philosophy and psychology. Around that time he started courting Josefine Anna Henninger, who later became his
wife.
</item 1>

<item 2>
Karl Popper
In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University
College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the
Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to
become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific
method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he
remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last
months of her life; she died in November that year.
</item 2>

<item 3>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 3>

<item 4>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 4>

<item 5>
Klaus Mehnert
Klaus Mehnert (October 10, 1906, Moscow, Russia – January 2, 1984, Freudenstadt, Germany) was a globetrotting German political scientist and a journalist. As a
scholar, he was a prolific author; as a journalist, he practiced in the USSR as a correspondent, in China as a publisher, and in Germany. He was a professor at
two American universities before World War II. In the late 1970s he authored several books on recent youth led political movements (youth movements) in various
Western countries.
</item 5>

<item 6>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 6>

<item 7>
Karl Popper
After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back
again to the United Kingdom in 1986, settling in Kenley, Surrey.
</item 7>

<item 8>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 8>

<item 9>
The Book Thief (film)
The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based
on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during
the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered
by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
</item 9>

<item 10>
A. Carl Helmholz
Helmholz was born in Evanston, Illinois on May 24, 1915. He attended the Shattuck School military academy in Faribault, Minnesota, following which he went to
Harvard University for his undergraduate education. In 1936, Helmholz won a fellowship to study at the Cambridge University for one year. On the advice of his
family neighbour and future Nobel laureate Luis Alvarez, Helmolz moved to the University of California, Berkeley for his graduate education.
</item 10>

<item 11>
Friedrich Hayek
During Hayek's years at the University of Vienna, Carl Menger's work on the explanatory strategy of social science and Friedrich von Wieser's commanding
presence in the classroom left a lasting influence on him. Upon the completion of his examinations, Hayek was hired by Ludwig von Mises on the recommendation of
Wieser as a specialist for the Austrian government working on the legal and economic details of the Treaty of Saint Germain. Between 1923 and 1924 Hayek worked
as a research assistant to Prof. Jeremiah Jenks of New York University, compiling macroeconomic data on the American economy and the operations of the US
Federal Reserve.
</item 11>

<item 12>
Karl Popper
In 2004, philosopher and psychologist Michel ter Hark (Groningen, The Netherlands) published a book, called Popper, Otto Selz and the rise of evolutionary
epistemology, in which he claimed that Popper took some of his ideas from his tutor, the German psychologist Otto Selz. Selz never published his ideas, partly
because of the rise of Nazism, which forced him to quit his work in 1933, and the prohibition of referring to Selz' work. Popper, the historian of ideas and his
scholarship, is criticised in some academic quarters for his rejection of Plato, Hegel and Marx.
</item 12>

<item 13>
Alexander Gerschenkron
Born in Odessa, then part of the Russian Empire, Gerschenkron fled the country during the Russian Civil War in 1920 to Austria, where he attended the University
of Vienna, earning a doctorate in 1928. After the Anschluss in 1938, he emigrated to the United States.
</item 13>

<item 14>
Simon Blackburn
He retired as the professor of philosophy at the University of Cambridge in 2011, but remains a distinguished research professor of philosophy at the University
of North Carolina at Chapel Hill, teaching every fall semester. He is also a Fellow of Trinity College, Cambridge, and a member of the professoriate of New
College of the Humanities. He was previously a Fellow of Pembroke College, Oxford and has also taught full-time at the University of North Carolina as an Edna
J. Koury Professor. He is a former president of the Aristotelian Society, having served the 2009–2010 term. He was elected a Fellow of the British Academy in
2002 and a Foreign Honorary Fellow of the American Academy of Arts & Sciences in 2008.
</item 14>

<item 15>
Friedrich Hayek
From 1962 until his retirement in 1968, he was a professor at the University of Freiburg, West Germany, where he began work on his next book, Law, Legislation
and Liberty. Hayek regarded his years at Freiburg as "very fruitful". Following his retirement, Hayek spent a year as a visiting professor of philosophy at the
University of California, Los Angeles, where he continued work on Law, Legislation and Liberty, teaching a graduate seminar by the same name and another on the
philosophy of social science. Primary drafts of the book were completed by 1970, but Hayek chose to rework his drafts and finally brought the book to
publication in three volumes in 1973, 1976 and 1979.
</item 15>

<item 16>
Stefan Lehner
From 1978–2004 he lived and worked in Fribourg (Switzerland), and also studied Philosophy, Mathematics, Language and Communication Coach in Enterprises, and was
member of the Committee of the Art Laboratory Belluard Bollwerk International.
</item 16>

<item 17>
Friedrich Hayek
On his mother's side, Hayek was second cousin to the philosopher Ludwig Wittgenstein. His mother often played with Wittgenstein's sisters, and had known Ludwig
well. As a result of their family relationship, Hayek became one of the first to read Wittgenstein's Tractatus Logico-Philosophicus when the book was published
in its original German edition in 1921. Although Hayek met Wittgenstein on only a few occasions, Hayek said that Wittgenstein's philosophy and methods of
analysis had a profound influence on his own life and thought. In his later years, Hayek recalled a discussion of philosophy with Wittgenstein, when both were
officers during World War I. After Wittgenstein's death, Hayek had intended to write a biography of Wittgenstein and worked on collecting family materials; and
he later assisted biographers of Wittgenstein.
</item 17>

<item 18>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 18>

<item 19>
Friedrich Hayek
During World War II, Hayek began the ‘Abuse of Reason’ project. His goal was to show how a number of then-popular doctrines and beliefs had a common origin in
some fundamental misconceptions about the social science. In his philosophy of science, which has much in common with that of his good friend Karl Popper, Hayek
was highly critical of what he termed scientism: a false understanding of the methods of science that has been mistakenly forced upon the social sciences, but
that is contrary to the practices of genuine science. Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification
with the associationists' false view that all scientific explanations are simple two-variable linear relationships.
</item 19>

<item 20>
Friedrich Hayek
At the University of Vienna, Hayek earned doctorates in law and political science in 1921 and 1923 respectively; and he also studied philosophy, psychology, and
economics. For a short time, when the University of Vienna closed, Hayek studied in Constantin von Monakow's Institute of Brain Anatomy, where Hayek spent much
of his time staining brain cells. Hayek's time in Monakow's lab, and his deep interest in the work of Ernst Mach, inspired Hayek's first intellectual project,
eventually published as The Sensory Order (1952). It located connective learning at the physical and neurological levels, rejecting the "sense data"
associationism of the empiricists and logical positivists. Hayek presented his work to the private seminar he had created with Herbert Furth called the
Geistkreis.
</item 20>
=== END ITEM id=538b7481ef975248 ===

=== ITEM id=66bc1388c9d58ecd ===
Gold sentences and facts:
Sentence 0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana Mikael which not return for her third season.
  Fact 0.0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei.
  Fact 0.1: The Biggest Loser Brunei is the Bruneian version of the NBC reality television series The Biggest Loser.
  Fact 0.2: The season is called Lose It All because it is the biggest show of Brunei's series.
  Fact 0.3: The season aims to prove to people that they should keep losing weight, whether on the ranch or outside the ranch.
  Fact 0.4: The season premiered March 13, 2012.
  Fact 0.5: The season introduced the new trainer Cristine Phoebe.
  Fact 0.6: Cristine Phoebe replaced Juliana Mikael.
  Fact 0.7: Juliana Mikael did not return for her third season.
Sentence 1: Lumapas is a mukim in the Brunei-Muara district of Brunei. It is located in the south of the Brunei-Muara district, bordering the water village mukims and Mukim Kianggeh to the north, Mukim Kota Batu and Pulau Berambang (Kota Batu) to the north and east, Limbang, Sarawak (Malaysia) to the east and south, Mukim Pengkalan Batu to the west and Mukim Kilanas to the west and north.
  Fact 1.0: Lumapas is a mukim in the Brunei-Muara district of Brunei.
  Fact 1.1: Lumapas is located in the south of the Brunei-Muara district.
  Fact 1.2: Lumapas borders the water village mukims to the north.
  Fact 1.3: Lumapas borders Mukim Kianggeh to the north.
  Fact 1.4: Lumapas borders Mukim Kota Batu to the north and east.
  Fact 1.5: Lumapas borders Pulau Berambang (Kota Batu) to the north and east.
  Fact 1.6: Lumapas borders Limbang, Sarawak (Malaysia), to the east and south.
  Fact 1.7: Lumapas borders Mukim Pengkalan Batu to the west.
  Fact 1.8: Lumapas borders Mukim Kilanas to the west and north.
Sentence 2: Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully monetize the format and provide the foundation for financial success enjoyed to this day
  Fact 2.0: Soft rock reached its commercial peak in the mid-to-late 1970s.
  Fact 2.1: Toto was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.2: England Dan & John Ford Coley was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.3: Air Supply was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.4: Seals and Crofts was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.5: America was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.6: The reformed Fleetwood Mac was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.7: Fleetwood Mac's Rumours (1977) was the best-selling album of the decade.
  Fact 2.8: By 1977, some radio stations, like New York's WTFM, had switched to an all-soft rock format.
  Fact 2.9: By 1977, NBC-owned WYNY had switched to an all-soft rock format.
  Fact 2.10: By the 1980s, tastes had changed and radio formats reflected this change.
  Fact 2.11: Journey was among the musical artists reflecting the changed radio formats of the 1980s.
  Fact 2.12: Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band.
  Fact 2.13: Walter Sabo's team took the format from a background to a foreground listening experience.
  Fact 2.14: Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu, and Tom Parker are major radio stars.
  Fact 2.15: The addition of these major radio stars made it possible to fully monetize the format.
  Fact 2.16: The addition of these major radio stars provided the foundation for financial success enjoyed to this day.

Retrieved items:
<item 1>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 1>

<item 2>
Winners & Losers
Winners & Losers is an Australian television drama series first broadcast on the Seven Network on 22 March 2011. It was created by the producers of "Packed to
the Rafters" and is aired in the show's former time slot. "Winners & Losers" focuses on the lives of four women living in Melbourne, after they win a large
amount of money in the Oz Lotto. Seven renewed "Winners & Losers" for a second season in July 2011 and it began airing from 26 June 2012. Two months later, it
was announced the series had been renewed for a third season. A fourth season was confirmed on 19 December 2013. A fifth season was confirmed on 3 December
2014.
</item 2>

<item 3>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 3>

<item 4>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 4>

<item 5>
The Biggest Loser Brunei: Lose It All
The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television
series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight
weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana
Mikael which not return for her third season.
</item 5>

<item 6>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 6>

<item 7>
Ali Vincent
Alison "Ali" Vincent is the winner of the of the fitness reality television show "The Biggest Loser", which aired in early 2008. Vincent's in-competition weight
loss of 112 pounds earned her a $250,000 prize, and the first win by a female of a United States "The Biggest Loser" season. Vincent is to be featured as a
spokeswoman in print and television advertisements for fitness center chain 24 Hour Fitness, Biggest Loser ProteinG manufactured by Designer Whey and Infinity
Insurance.
</item 7>

<item 8>
The Biggest Loser (season 5)
The Biggest Loser: Couples is the fifth season of the NBC reality television series "The Biggest Loser". The fifth season premiered on January 1, 2008 with ten
overweight couples competing for a cash prize of $250,000. This season featured Alison Sweeney as the host, with trainers Bob Harper and Jillian Michaels; all
three returning from season four.
</item 8>

<item 9>
The Biggest Loser (season 16)
The Biggest Loser: Glory Days is the sixteenth season of The Biggest Loser which premiered on September 11, 2014 on NBC. Bob Harper and Dolvett Quince returned
as trainers, while Jillian Michaels decided to leave the show. There are two new trainers this season: Jessie Pavelka and Jennifer Widerstrom. This season, the
contestants are all former athletes including former National Football League players and Olympic Gold medalists. The contestants competed to win a $250,000
prize which was awarded to Toma Dobrosavljevic, the contestant with the highest percentage of weight loss.
</item 9>

<item 10>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 10>
=== END ITEM id=66bc1388c9d58ecd ===

=== ITEM id=27c3be41b726d450 ===
Gold sentences and facts:
Sentence 0: The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open. In the final, Andy Murray defeated defending champion Novak Djokovic 7 -- 6, 7 -- 5, 2 -- 6, 3 -- 6, 6 -- 2 to win the match. It was the equal - longest US Open men's final in history, lasting 4 hours and 54 minutes (equalling the 1988 US Open final played by Ivan Lendl and Mats Wilander), and the equal second - longest men's final in the Open era, only behind the 2012 Australian Open final. By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles title, and the first British man in the Open Era to do so. The match is a significant part of the rivalry between the two players. This match also marked a milestone for Murray, as it was his 100th match win at a grand slam tournament.
  Fact 0.0: The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open.
  Fact 0.1: In the final, Andy Murray defeated defending champion Novak Djokovic 7–6, 7–5, 2–6, 3–6, 6–2 to win the match.
  Fact 0.2: The final was the equal-longest US Open men's final in history, lasting 4 hours and 54 minutes.
  Fact 0.3: The final equalled the 1988 US Open final played by Ivan Lendl and Mats Wilander in length.
  Fact 0.4: The final was the equal second-longest men's final in the Open era, behind only the 2012 Australian Open final.
  Fact 0.5: By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles title.
  Fact 0.6: Murray was the first British man in the Open Era to win a Grand Slam singles title.
  Fact 0.7: The match is a significant part of the rivalry between the two players.
  Fact 0.8: The match was Murray's 100th match win at a grand slam tournament.
Sentence 1: Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions, defeating Eric Butorac and Jean-Julien Rojer in the final.
  Fact 1.0: Andy Murray and Jamie Murray were the defending champions in men's doubles but decided to participate at Basel instead.
  Fact 1.1: Bob and Mike Bryan became the new champions.
  Fact 1.2: Bob and Mike Bryan defeated Eric Butorac and Jean-Julien Rojer in the final.

Retrieved items:
<item 1>
2015 Australian Open – Men's Singles
Men's Singles 2015 Australian Open Champion Novak Djokovic Runner - up Andy Murray Final score 7 -- 6, 6 -- 7, 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC)
Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ←
2014 Australian Open 2016 →
</item 1>

<item 2>
2010 Sony Ericsson Open – Men's Singles
Andy Roddick beat Tomáš Berdych 7–5, 6–4 to win his first Masters 1000 event since 2006. It was his second title at the Sony Ericsson Open and his second title
of 2010.
</item 2>

<item 3>
2017 Australian Open – Men's Singles
Men's Singles 2017 Australian Open Champion Roger Federer Runner - up Rafael Nadal Final score 6 -- 4, 3 -- 6, 6 -- 1, 3 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2016 Australian Open 2018 →
</item 3>

<item 4>
2018 US Open – Men's Singles
Men's Singles 2018 US Open Champion Novak Djokovic Runner - up Juan Martín del Potro Final score 6 -- 3, 7 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8 WC) Seeds 32
Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 US
Open 2019 →
</item 4>

<item 5>
2012 US Open – Men's singles final
The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open. In the final, Andy Murray defeated
defending champion Novak Djokovic 7 -- 6, 7 -- 5, 2 -- 6, 3 -- 6, 6 -- 2 to win the match. It was the equal - longest US Open men's final in history, lasting 4
hours and 54 minutes (equalling the 1988 US Open final played by Ivan Lendl and Mats Wilander), and the equal second - longest men's final in the Open era, only
behind the 2012 Australian Open final. By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles
title, and the first British man in the Open Era to do so. The match is a significant part of the rivalry between the two players. This match also marked a
milestone for Murray, as it was his 100th match win at a grand slam tournament.
</item 5>

<item 6>
US Open (tennis)
In 1978 the tournament moved from the West Side Tennis Club, Forest Hills, Queens to the larger USTA National Tennis Center in Flushing Meadows, Queens, three
miles to the north. In the process, the tournament switched the court surface from clay, used in the last three years at Forest Hills, to hard courts. Jimmy
Connors is the only individual to have won US Open singles titles on all three surfaces (grass, clay, hardcourt), while Chris Evert is the only woman to win on
two surfaces (clay, hardcourt). The US Open is the only Grand Slam tournament that has been played every year since its inception. During the 2006 US Open, the
complex was renamed the USTA Billie Jean King National Tennis Center in honor of four - time tournament champion and women's tennis pioneer Billie Jean King.
</item 6>

<item 7>
2017 US Open – Women's Singles
Women's Singles 2017 US Open Champion Sloane Stephens Runner - up Madison Keys Final score 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events Singles
men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2016 US Open 2018 →
</item 7>

<item 8>
2018 Australian Open – Men's Singles
Men's Singles 2018 Australian Open Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2, 6 -- 7, 6 -- 3, 3 -- 6, 6 -- 1 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2017 Australian Open 2019 →
</item 8>

<item 9>
2011 Valencia Open 500 – Doubles
Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions,
defeating Eric Butorac and Jean-Julien Rojer in the final.
</item 9>

<item 10>
2018 Wimbledon Championships
000,000 Surface Grass Location Church Road SW19, Wimbledon, London, United Kingdom Venue All England Lawn Tennis and Croquet Club Champions Men's Singles Novak
Djokovic Women's Singles Angelique Kerber Men's Doubles Mike Bryan / Jack Sock Women's Doubles Barbora Krejčíková / Kateřina Siniaková Mixed Doubles Alexander
Peya / Nicole Melichar Boys' Singles Tseng Chun - hsin Girls' Singles Iga Świątek Boys' Doubles Yankı Erel / Otto Virtanen Girls' Doubles Wang Xinyu / Wang Xiyu
Gentlemen's Invitation Doubles Tommy Haas / Mark Philippoussis Ladies' Invitation Doubles Kim Clijsters / Rennae Stubbs Senior Gentlemen's Invitation Doubles
Jonas Björkman / Todd Woodbridge Wheelchair Men's Singles Stefan Olsson Wheelchair Women's Singles Diede de Groot Wheelchair Men's Doubles Alfie Hewett / Gordon
Reid Wheelchair Women's Doubles Diede de Groot / Yui Kamiji Wheelchair Quad Doubles Andrew Lapthorne / David Wagner ← 2017 Wimbledon Championships 2019 →
</item 10>
=== END ITEM id=27c3be41b726d450 ===
