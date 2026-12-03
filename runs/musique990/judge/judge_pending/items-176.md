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

=== ITEM id=892d0482e6e85665 ===
Gold sentences and facts:
Sentence 0: "Just Got Started Lovin' You" is a song co-written and recorded by American country music artist James Otto. It was released in July 2007 as the first single from his album "Sunset Man". On the Hot Country Songs chart dated for May 17, 2008, the song has also become Otto's first (and to date, his only) number-one hit. The song was also the number one song on Billboard's year-end 2008 Hot Country Songs chart.
  Fact 0.0: 'Just Got Started Lovin' You' is a song co-written and recorded by American country music artist James Otto.
  Fact 0.1: 'Just Got Started Lovin' You' was released in July 2007.
  Fact 0.2: 'Just Got Started Lovin' You' was the first single from James Otto's album 'Sunset Man'.
  Fact 0.3: 'Just Got Started Lovin' You' is Otto's first number-one hit on the Hot Country Songs chart dated May 17, 2008.
  Fact 0.4: 'Just Got Started Lovin' You' is Otto's only number-one hit to date.
  Fact 0.5: 'Just Got Started Lovin' You' was the number one song on Billboard's year-end 2008 Hot Country Songs chart.
Sentence 1: Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
  Fact 1.0: Sunset Man is the second studio album from American country music singer James Otto.
  Fact 1.1: Sunset Man was released April 8, 2008 on Warner Bros. Records.
  Fact 1.2: The lead-off single from Sunset Man, 'Just Got Started Lovin' You', reached Number One on the Billboard Hot Country Songs charts in May 2008.
  Fact 1.3: 'For You' followed the lead-off single from Sunset Man.
  Fact 1.4: 'These Are the Good Ole Days' followed the lead-off single from Sunset Man.
  Fact 1.5: 'For You' and 'These Are the Good Ole Days' both peaked in the mid-30s.
  Fact 1.6: As of May 2010, Sunset Man has sold 389,000 according to Nielsen SoundScan.
Sentence 2: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 2.0: Warner Bros. Records has parent company Warner Music Group.
  Fact 2.1: Warner Bros. Records was founded March 19, 1958.
  Fact 2.2: The source describes Warner Bros. Records as founded 60 years ago.
  Fact 2.3: Warner Bros. Records was founded by James Conkling.
  Fact 2.4: Warner Bros. Records is self-distributed in the US.
  Fact 2.5: WEA International distributes Warner Bros. Records outside the US.
  Fact 2.6: Rhino Entertainment Company distributes Warner Bros. Records re-issues.
  Fact 2.7: Warner Bros. Records has the genre listed as Various.
  Fact 2.8: Warner Bros. Records has country of origin United States.
  Fact 2.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 2.10: Warner Bros. Records' official website is warnerbrosrecords.com.

Retrieved items:
<item 1>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 1>

<item 2>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 2>

<item 3>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 3>

<item 4>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 4>

<item 5>
Sony Music
Wallerstein, who was promoted at the end of 1947 from president to chairman of the record company, restored Columbia's status as a leading record company and
spearheaded the successful introduction of the long playing (LP) record before he retired as Columbia's chairman in 1951. James Conkling then became head of
Columbia Records. Also in 1951, Columbia severed its ties with the EMI-owned record label of the same name and began a UK distribution deal with Philips
Records, whereas Okeh Records continued to be distributed by EMI on the Columbia label.
</item 5>

<item 6>
Just Got Started Lovin' You
"Just Got Started Lovin' You" is a song co-written and recorded by American country music artist James Otto. It was released in July 2007 as the first single
from his album "Sunset Man". On the Hot Country Songs chart dated for May 17, 2008, the song has also become Otto's first (and to date, his only) number-one
hit. The song was also the number one song on Billboard's year-end 2008 Hot Country Songs chart.
</item 6>

<item 7>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 7>

<item 8>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 8>

<item 9>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 9>

<item 10>
Sunset Man
Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just
Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole
Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
</item 10>
=== END ITEM id=892d0482e6e85665 ===

=== ITEM id=8292c3e3585c1695 ===
Gold sentences and facts:
Sentence 0: Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''. Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
  Fact 0.0: Sylvester is a name derived from the Latin adjective silvestris.
  Fact 0.1: Silvestris means 'wooded' or 'wild'.
  Fact 0.2: Silvestris derives from the noun silva, meaning 'woodland'.
  Fact 0.3: Classical Latin spells Sylvester with i.
  Fact 0.4: In Classical Latin, y represented a separate sound distinct from i.
  Fact 0.5: The y sound was not a native Latin sound but was used in transcriptions of foreign words.
  Fact 0.6: After the Classical period, y came to be pronounced as i.
  Fact 0.7: Spellings with Sylv- in place of Silv- date from after the Classical period.
Sentence 1: Fastrada became the third wife of Charlemagne, marrying him in October 783 at Worms, Germany, a few months after Queen Hildegard’s death. A probable reason behind the marriage was to solidify a Frankish alliance east of the Rhine when Charles was still fighting the Saxons.
  Fact 1.0: Fastrada became the third wife of Charlemagne.
  Fact 1.1: Fastrada married Charlemagne in October 783 at Worms, Germany.
  Fact 1.2: The marriage took place a few months after Queen Hildegard's death.
  Fact 1.3: A probable reason for the marriage was to solidify a Frankish alliance east of the Rhine.
  Fact 1.4: Charles was still fighting the Saxons when he married Fastrada.
Sentence 2: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 2.0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the Carolingian Renaissance.
  Fact 2.1: Literacy increased during the Carolingian Renaissance.
  Fact 2.2: Development in the arts increased during the Carolingian Renaissance.
  Fact 2.3: Development in architecture increased during the Carolingian Renaissance.
  Fact 2.4: Development in jurisprudence increased during the Carolingian Renaissance.
  Fact 2.5: Liturgical and scriptural studies increased during the Carolingian Renaissance.
  Fact 2.6: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 2.7: Alcuin brought the education available in the monasteries of Northumbria to Aachen.
  Fact 2.8: Charlemagne's chancery, or writing office, made use of a new script known today as Carolingian minuscule.
  Fact 2.9: Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 2.10: Charlemagne sponsored changes in church liturgy.
  Fact 2.11: Charlemagne imposed the Roman form of church service on his domains.
  Fact 2.12: Charlemagne sponsored the use of Gregorian chant in liturgical music for the churches.
  Fact 2.13: An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics.
  Fact 2.14: The copying, correcting, and dissemination of basic works had the aim of encouraging learning.
  Fact 2.15: New works on religious topics were produced during this period.
  Fact 2.16: Schoolbooks were produced during this period.
  Fact 2.17: Grammarians of the period modified the Latin language.
  Fact 2.18: Grammarians changed Latin from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government.
  Fact 2.19: By the reign of Charlemagne, the language had so diverged from Classical Latin that it was later called Medieval Latin.

Retrieved items:
<item 1>
Dialect
The Sardinian language is considered to be its own Romance language family, separate not only from standard Italian but also the wider Italo-Dalmatian family,
and it includes the Campidanese Sardinian and Logudorese Sardinian variants. However, Gallurese, Sassarese, and Corsican are also spoken in Sardinia, and these
languages are considered closely related or derived from the Italian Tuscan language and thus are Italo-Dalmatian languages. Furthermore, the Gallo-Romance
language of Ligurian and the Catalan Algherese dialect are also spoken in Sardinia.
</item 1>

<item 2>
Vibullia Alcia Agrippina
Herodes Atticus with his wife, the Roman Aristocrat Aspasia Annia Regilla, had erected a great outdoor nymphaeum (a monumental fountain) at Olympia, Greece. The
monumental fountain features statues and honors members of the ruling imperial family, relatives of Herodes Atticus and his wife. Among the statues is a statue
of Vibullia. The statue bust of Vibullia is on display at the Archaeological Museum of Olympia.
</item 2>

<item 3>
Julia the Younger
Her younger sister Agrippina the Elder and youngest full brother, Marcus Vipsanius Agrippa Postumus, were named after their natural father only until Agrippa
Postumus was adopted by Augustus as "Marcus Julius Caesar Agrippa Postumus". Likewise, her eldest half-sisters, Vipsania Agrippina and Vipsania Marcella, were
named after their father. Her younger half-brother, unnamed in contemporary sources, was later sometimes dubbed "Tiberillus," after his father Tiberius, and
died young.
</item 3>

<item 4>
Korean language
Paleosiberian is not a language family per se, but a term of convenience for genetically unrelated languages that predate other regional language families such
as Tungusic and Turkic. Korean is agglutinative in its morphology and SOV in its syntax.
</item 4>

<item 5>
Sylvester
Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''.
Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions
of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
</item 5>

<item 6>
Greeks
Greek surnames were widely in use by the 9th century supplanting the ancient tradition of using the father’s name, however Greek surnames are most commonly
patronymics. Commonly, Greek male surnames end in -s, which is the common ending for Greek masculine proper nouns in the nominative case. Exceptionally, some
end in -ou, indicating the genitive case of this proper noun for patronymic reasons. Although surnames in mainland Greece are static today, dynamic and changing
patronymic usage survives in middle names where the genitive of father's first name is commonly the middle name (this usage having been passed on to the
Russians). In Cyprus, by contrast, surnames follow the ancient tradition of being given according to the father’s name. Finally, in addition to Greek-derived
surnames many have Latin, Turkish and Italian origin.
</item 6>

<item 7>
Saxon feud
The Saxon feud was a confrontation between the East Frisian Count Edzard I and George, Duke of Saxony in the years 1514-1517. The war took place predominantly
on East Frisian soil and destroyed large parts of the region.
</item 7>

<item 8>
The Faerie Queene
Throughout The Faerie Queene, Spenser creates ``a network of allusions to events, issues, and particular persons in England and Ireland ''including Mary, Queen
of Scots, the Spanish Armada, the English Reformation, and even the Queen herself. It is also known that James VI of Scotland read the poem, and was very
insulted by Duessa -- a very negative depiction of his mother, Mary, Queen of Scots. The Faerie Queene was then banned in Scotland. This led to a significant
decrease in Elizabeth's support for the poem. Within the text, both the Faerie Queene and Belphoebe serve as two of the many personifications of Queen
Elizabeth, some of which are`` far from complimentary''.
</item 8>

<item 9>
Old English
A later literary standard, dating from the later 10th century, arose under the influence of Bishop Æthelwold of Winchester, and was followed by such writers as
the prolific Ælfric of Eynsham ("the Grammarian"). This form of the language is known as the "Winchester standard", or more commonly as Late West Saxon. It is
considered to represent the "classical" form of Old English. It retained its position of prestige until the time of the Norman Conquest, after which English
ceased for a time to be of importance as a literary language.
</item 9>

<item 10>
Surena
Surena or Suren, also known as Rustaham Suren (died 53 BC) was a Parthian "spahbed" ("general" or "commander") during the 1st century BC. He was the leader of
the House of Suren and was best known for defeating the Romans in the Battle of Carrhae. Under his command Parthians decisively defeated a numerically superior
Roman invasion force under the command of Marcus Licinius Crassus. It is commonly seen as one of the earliest and most important battles between the Roman and
Parthian empires and one of the most crushing defeats in Roman history.
</item 10>

<item 11>
Julia the Younger
Julia the Younger was not a member of the Julian gens by birth: being the daughter of Marcus Vipsanius Agrippa made her a "Vipsania Agrippina" by birth,
although there are no contemporary sources that show that that name was ever used for her. She came to belong to the household of the Julio-Claudian dynasty as
she was raised and instructed by her maternal grandfather Augustus. Further, Augustus adopted Tiberius as his son (and heir), while Tiberius was remarried to
Julia the Elder. Augustus became something of a "paternal" grandfather to Julia the Elder's children, too, including Julia the Younger. A "formal" adoption "in
the family of the Caesars" among the offspring of Agrippa and Julia the Elder is however only recorded regarding Vipsania Julia's brothers Gaius Vipsanius
Agrippa—hence Gaius Julius Caesar—and Lucius Vipsanius Agrippa—hence Lucius Julius Caesar.
</item 11>

<item 12>
Julia Livilla
Julia Livilla was the youngest great-granddaughter of Emperor Augustus, great-niece and adoptive granddaughter of the Emperor Tiberius, sister of the Emperor
Caligula, niece of the Emperor Claudius, and through her eldest sister Agrippina the Younger, maternal aunt of the Emperor Nero. In most ancient literary
sources, on inscriptions and on coins, she is simply called "Julia". It is possible that she dropped the use of her cognomen after the "damnatio memoriae" of
her paternal aunt Livilla (sister of Germanicus and Claudius) after whom she was named. However, on her sepulchral inscription, she is explicitly named
"Livilla, daughter of Germanicus", which suggests that in her time she was called either "Julia" or "Livilla".
</item 12>

<item 13>
Fédora
Fédora is a play by the French author Victorien Sardou. The first production in 1882 starred Sarah Bernhardt in the title role of Princess Fédora Romazov. She
wore a soft felt hat in that role which was soon a popular fashion for women; the hat became known as a fedora.
</item 13>

<item 14>
Griselda (A. Scarlatti)
Griselda is an opera seria in three acts by the Italian composer Alessandro Scarlatti, the last of Scarlatti’s operas to survive completely today. The libretto
is by Apostolo Zeno, with revisions by an anonymous author. Zeno wrote his work in 1701 and it had already been set by Pollarolo and Antonio Maria Bononcini
(Albinoni, Giovanni Bononcini and Vivaldi would later produce versions). It is based on the story of Patient Griselda from Boccaccio's "Decameron". Scarlatti's
opera was first performed at the Teatro Capranica, Rome in January, 1721 with an all-male cast (five castratos and a tenor).
</item 14>

<item 15>
Slavs
The word slovo ("word") and the related slava ("fame") and slukh ("hearing") originate from the Proto-Indo-European root *ḱlew- ("be spoken of, fame"), cognate
with Ancient Greek κλῆς (klês - "famous"), whence the name Pericles, and Latin clueo ("be called"), and English loud.
</item 15>

<item 16>
La Silvia
La Silvia (RV 734) is an "dramma pastorale per musica" in three acts by Antonio Vivaldi to an Italian libretto by Enrico Bissari. It was first performed on 28
August 1721 at the Teatro Regio Ducale in Milan on the occasion of the birthday celebrations of the Austrian Empress Elisabeth Christine, wife of Emperor
Charles VI of Austria.
</item 16>

<item 17>
Fastrada
Fastrada became the third wife of Charlemagne, marrying him in October 783 at Worms, Germany, a few months after Queen Hildegard’s death. A probable reason
behind the marriage was to solidify a Frankish alliance east of the Rhine when Charles was still fighting the Saxons.
</item 17>

<item 18>
Roman (given name)
Roman is a male first name. It has distant origins dating back to the Roman Empire and the Latin language. It comes from the Latin word ``romanus '', which
means`` of Rome''. In this initial sense, the title ``Roman ''means`` a citizen of the Roman Empire'', a man of Roman (or Byzantine) culture, Latin or Greek.
The name day festival for Roman may take place on different days depending on the country.
</item 18>

<item 19>
Somerset
The people of Somerset are mentioned in the Anglo-Saxon Chronicle's entry for AD 845, in the inflected form "Sumursætum", and the county is recorded in the
entry for 1015 using the same name. The archaic name Somersetshire was mentioned in the Chronicle's entry for 878. Although "Somersetshire" was in common use as
an alternative name for the county, it went out of fashion in the late 19th century, and is no longer used possibly due to the adoption of "Somerset" as the
county's official name after the establishment of the county council in 1889. As with other counties not ending in "shire," the suffix was superfluous, as there
was no need to differentiate between the county and a town within it.
</item 19>

<item 20>
Antonia the Elder
Antonia Major also known as Julia Antonia Major (Latin: Antonia Maior, "PIR" A 884) (born August/September 39 BC), also known as Antonia the Elder, was a
daughter of Triumvir Mark Antony and Octavia the Younger and a relative of the first Roman emperors of the Julio-Claudian dynasty. She was a niece of the first
emperor Augustus, step cousin of the emperor Tiberius, paternal great-aunt of the emperor Caligula, maternal aunt and great-aunt-in law of the emperor Claudius,
and paternal grandmother and maternal great-great aunt of the emperor Nero.
</item 20>
=== END ITEM id=8292c3e3585c1695 ===
