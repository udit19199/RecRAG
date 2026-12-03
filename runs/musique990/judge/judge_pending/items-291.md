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

This file has 7 items.

=== ITEM id=6a783dfe5f1a2d51 ===
Gold sentences and facts:
Sentence 0: Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites, but were long unable to obtain reference values for the isotope ratios in the Sun, believed to be the same as those of the primordial solar nebula. Analysis of a silicon wafer exposed to the solar wind in space and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than does the Earth. The measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of dust grains that formed the Earth.
  Fact 0.0: Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites.
  Fact 0.1: Planetary geologists were long unable to obtain reference values for the isotope ratios in the Sun.
  Fact 0.2: The isotope ratios in the Sun are believed to be the same as those of the primordial solar nebula.
  Fact 0.3: Analysis of a silicon wafer exposed to the solar wind and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than the Earth.
  Fact 0.4: The measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of the dust grains that formed the Earth.
Sentence 1: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of scientific works of the Hellenistic Era.
  Fact 1.0: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System.
  Fact 1.1: Historically, Heliocentrism was opposed to geocentrism, which placed the Earth at the center.
  Fact 1.2: The notion that the Earth revolves around the Sun was proposed as early as the 3rd century BC by Aristarchus of Samos.
  Fact 1.3: At least in the medieval world, Aristarchus's Heliocentrism attracted little attention.
  Fact 1.4: Aristarchus's Heliocentrism possibly attracted little attention because of the loss of scientific works of the Hellenistic Era.

Retrieved items:
<item 1>
Nebular hypothesis
The birth of the modern widely accepted theory of planetary formation -- the solar nebular disk model (SNDM) -- can be traced to the Soviet astronomer Victor
Safronov. His 1969 book Evolution of the protoplanetary cloud and formation of the Earth and the planets, which was translated to English in 1972, had a long -
lasting effect on the way scientists think about the formation of the planets. In this book almost all major problems of the planetary formation process were
formulated and some of them solved. Safronov's ideas were further developed in the works of George Wetherill, who discovered runaway accretion. While originally
applied only to the Solar System, the SNDM was subsequently thought by theorists to be at work throughout the Universe; as of 1 December 2017 astronomers have
discovered 3,710 extrasolar planets in our galaxy.
</item 1>

<item 2>
PSR J1719−1438
PSR J1719-1438 was discovered in 2011 by the High Time Resolution Survey, a radio astronomy search for astronomical objects that rapidly vary in radio
brightness, such as pulsars. Timing measurements using the Parkes Telescope and Lovell Telescope showed that it has a low-mass companion: PSR J1719-1438 b. The
companion has a mass similar to that of Jupiter, but 40% of the diameter. It orbits the pulsar with a period of 2 hours 10 minutes and 37 seconds, at a distance
of around 600,000 km (0.89 solar radii). The companion is likely the remnant of a star whose outer layers were siphoned off by the more massive pulsar.
Calculations show the companion has a minimum density of 23 grams per cubic centimeter and is probably an ultra-low-mass carbon–oxygen white dwarf.
</item 2>

<item 3>
Nebular hypothesis
The nebular hypothesis is the most widely accepted model in the field of cosmogony to explain the formation and evolution of the Solar System (as well as other
planetary systems). It suggests that the Solar System formed from nebulous material. The theory was developed by Immanuel Kant and published in his Allgemeine
Naturgeschichte und Theorie des Himmels (``Universal Natural History and Theory of the Heavens ''), published in 1755. Originally applied to the Solar System,
the process of planetary system formation is now thought to be at work throughout the Universe. The widely accepted modern variant of the nebular hypothesis is
the solar nebular disk model (SNDM) or solar nebular model. It offered explanations for a variety of properties of the Solar System, including the nearly
circular and coplanar orbits of the planets, and their motion in the same direction as the Sun's rotation. Some elements of the original nebular hypothesis are
echoed in modern theories of planetary formation, but most elements have been superseded.
</item 3>

<item 4>
Oxygen
Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites, but were long unable to
obtain reference values for the isotope ratios in the Sun, believed to be the same as those of the primordial solar nebula. Analysis of a silicon wafer exposed
to the solar wind in space and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than does the Earth. The
measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of dust grains that
formed the Earth.
</item 4>

<item 5>
Sun
The Sun is the star at the center of the Solar System. It is a nearly perfect sphere of hot plasma, with internal convective motion that generates a magnetic
field via a dynamo process. It is by far the most important source of energy for life on Earth. Its diameter is about 1.39 million kilometers, i.e. 109 times
that of Earth, and its mass is about 330,000 times that of Earth, accounting for about 99.86% of the total mass of the Solar System. About three quarters of the
Sun's mass consists of hydrogen (~ 73%); the rest is mostly helium (~ 25%), with much smaller quantities of heavier elements, including oxygen, carbon, neon,
and iron.
</item 5>

<item 6>
Charles T. Kowal
Charles Thomas Kowal (November 8, 1940 – November 28, 2011) was an American astronomer known for his observations and discoveries in the Solar System. As a
staff astronomer at Caltech's Mount Wilson and Palomar Mountain observatories between 1961 and 1984, he found the first of a new class of Solar System objects,
the centaurs, discovered two moons of the planet Jupiter, and discovered or co-discovered a number of asteroids, comets and supernovae. He was awarded the James
Craig Watson Medal for his contributions to astronomy in 1979.
</item 6>

<item 7>
Jupiter
Jupiter has been called the Solar System's vacuum cleaner, because of its immense gravity well and location near the inner Solar System. It receives the most
frequent comet impacts of the Solar System's planets. It was thought that the planet served to partially shield the inner system from cometary bombardment.
However, recent computer simulations suggest that Jupiter does not cause a net decrease in the number of comets that pass through the inner Solar System, as its
gravity perturbs their orbits inward roughly as often as it accretes or ejects them. This topic remains controversial among scientists, as some think it draws
comets towards Earth from the Kuiper belt while others think that Jupiter protects Earth from the alleged Oort cloud. Jupiter experiences about 200 times more
asteroid and comet impacts than Earth.A 1997 survey of early astronomical records and drawings suggested that a certain dark surface feature discovered by
astronomer Giovanni Cassini in 1690 may have been an impact scar. The survey initially produced eight more candidate sites as potential impact observations that
he and others had recorded between 1664 and 1839. It was later determined, however, that these candidate sites had little or no possibility of being the results
of the proposed impacts.More recent discoveries include the following:
</item 7>

<item 8>
2997 Cabrera
It was discovered by the Felix Aguilar Observatory at Leoncito Astronomical Complex, Argentina, on 17 June 1974. It orbits the Sun in the central main-belt at a
distance of 2.0–3.1 AU once every 4 years and 1 month (1,492 days). Its orbit has an eccentricity of 0.20 and an inclination of 7° with respect to the ecliptic.
</item 8>

<item 9>
Hellenistic period
Astronomers like Hipparchus (c. 190 – c. 120 BC) built upon the measurements of the Babylonian astronomers before him, to measure the precession of the Earth.
Pliny reports that Hipparchus produced the first systematic star catalog after he observed a new star (it is uncertain whether this was a nova or a comet) and
wished to preserve astronomical record of the stars, so that other new stars could be discovered. It has recently been claimed that a celestial globe based on
Hipparchus's star catalog sits atop the broad shoulders of a large 2nd-century Roman statue known as the Farnese Atlas. Another astronomer, Aristarchos of Samos
developed a heliocentric system.
</item 9>

<item 10>
Heliocentrism
Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was
opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC
by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of
scientific works of the Hellenistic Era.
</item 10>
=== END ITEM id=6a783dfe5f1a2d51 ===

=== ITEM id=36ad7752fb6967cf ===
Gold sentences and facts:
Sentence 0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 0.0: Myanmar is also known as Burma.
  Fact 0.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 0.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 0.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 0.4: Myanmar lies to the southeast of the Himalayas.
  Fact 0.5: The Bay of Bengal is to the west of Myanmar.
  Fact 0.6: The Andaman Sea is to the south of Myanmar.
  Fact 0.7: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 1: Nam Khan is a river in Laos. It flows through Luang Prabang. It is a major tributary of the river Mekong, with which it joins at Luang Prabang.
  Fact 1.0: Nam Khan is a river in Laos.
  Fact 1.1: Nam Khan flows through Luang Prabang.
  Fact 1.2: Nam Khan is a major tributary of the river Mekong.
  Fact 1.3: Nam Khan joins the Mekong at Luang Prabang.
Sentence 2: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 2.0: Western European states discovered new maritime trade routes that allowed them to avoid the Ottoman trade monopoly.
  Fact 2.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 2.2: The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 2.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 2.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern.
  Fact 2.5: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 3: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 3.0: The Toungoo dynasty regrouped and defeated the Portuguese in 1613.
  Fact 3.1: The Toungoo dynasty defeated Siam in 1614.
  Fact 3.2: The Toungoo dynasty restored a smaller, more manageable kingdom.
  Fact 3.3: The restored Toungoo kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 3.4: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 3.5: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 3.6: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 3.7: Trade and secular administrative reforms of the Toungoo kings built a prosperous economy for more than 80 years.
  Fact 3.8: From the 1720s onward, the Toungoo kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 3.9: From the 1720s onward, the Toungoo kingdom faced a nagging rebellion in Lan Na.
  Fact 3.10: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 3.11: Hanthawaddy forces sacked Ava in 1752.
  Fact 3.12: The sacking of Ava in 1752 ended the 266-year-old Toungoo Dynasty.

Retrieved items:
<item 1>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 1>

<item 2>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 2>

<item 3>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 3>

<item 4>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 4>

<item 5>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 5>

<item 6>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 6>

<item 7>
Nong Nam Sai, Sikhio
Nong Nam Sai (หนองน้ำใส) is a sub-district, ("Tambon"), in the Sikhio District of Nakhon Ratchasima Province, Thailand. It was created in 1996, and covers
101 km², 18 villages, and 12,443 citizens.
</item 7>

<item 8>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 8>

<item 9>
Nam Khan
Nam Khan is a river in Laos. It flows through Luang Prabang. It is a major tributary of the river Mekong, with which it joins at Luang Prabang.
</item 9>

<item 10>
Myanmar
The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper
Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well
into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly
reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s
onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the
Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
</item 10>
=== END ITEM id=36ad7752fb6967cf ===

=== ITEM id=eee0a992338e3dd2 ===
Gold sentences and facts:
Sentence 0: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 0.0: Santa Monica was long inhabited by the Tongva people.
  Fact 0.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 0.2: The first non-indigenous group to set foot in the Santa Monica area was the party of explorer Gaspar de Portolà.
  Fact 0.3: The Portolà party camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769.
  Fact 0.4: There are two different versions of the naming of Santa Monica.
  Fact 0.5: One version says Santa Monica was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 0.6: The feast day of Saint Monica is actually May 4.
  Fact 0.7: Another version says Santa Monica was named by Juan Crespí on account of a pair of springs.
  Fact 0.8: The pair of springs are the Kuruvungna Springs (Serra Springs).
  Fact 0.9: The Kuruvungna Springs were reminiscent of the tears that Saint Monica shed over her son's early impiety.
Sentence 1: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 1.0: Sony Music Entertainment Inc. is sometimes known as Sony Music or SME.
  Fact 1.1: Sony Music Entertainment Inc. is an American music corporation.
  Fact 1.2: Sony Music Entertainment Inc. is managed and operated by Sony Corporation of America (SCA).
  Fact 1.3: Sony Corporation of America is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 1.4: Sony Music Entertainment was first founded in 1929 as American Record Corporation (ARC).
  Fact 1.5: In 1938, American Record Corporation was renamed Columbia Recording Corporation, following ARC's acquisition by CBS.
  Fact 1.6: In 1966, the company was reorganized to become CBS Records.
  Fact 1.7: In 1987, Sony Corporation of Japan bought the company.
  Fact 1.8: In 1991, Sony renamed the company SME.
  Fact 1.9: Sony Music is the world's second largest recorded music company, after Universal Music Group.
Sentence 2: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 2.0: The Right Stuff Records is a reissue record label.
  Fact 2.1: The Right Stuff Records was part of EMI.
  Fact 2.2: EMI is now owned by Universal Music Group.
  Fact 2.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 3: Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
  Fact 3.0: Långa nätter is the debut album by singer-songwriter Melissa Horn.
  Fact 3.1: Långa nätter was released April 30, 2008, on Sony Music Entertainment.
  Fact 3.2: Långa nätter was produced by Lasse Englund and Jan Radesjö.
  Fact 3.3: The album Långa nätter features the singles 'Långa nätter', 'En famn för mig' and 'Som jag hade dig förut'.
  Fact 3.4: 'Som jag hade dig förut' is a duet with Lars Winnerbäck.

Retrieved items:
<item 1>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 1>

<item 2>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 2>

<item 3>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 3>

<item 4>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 4>

<item 5>
Spice trade
The first country to attempt to circumnavigate Africa was Portugal, which had, since the early 15th century, begun to explore northern Africa under Henry the
Navigator. Emboldened by these early successes and eyeing a lucrative monopoly on a possible sea route to the Indies the Portuguese first crossed the Cape of
Good Hope in 1488 on an expedition led by Bartolomeu Dias. Just nine years later in 1497 on the orders of Manuel I of Portugal, four vessels under the command
of navigator Vasco da Gama rounded the Cape of Good Hope, continuing to the eastern coast of Africa to Malindi to sail across the Indian Ocean to Calicut, on
the Malabar Coast. in south India -- the capital of the local Zamorin rulers. The wealth of the Indies was now open for the Europeans to explore; the Portuguese
Empire was the earliest European seaborne empire to grow from the spice trade.
</item 5>

<item 6>
Sony Music
Wallerstein, who was promoted at the end of 1947 from president to chairman of the record company, restored Columbia's status as a leading record company and
spearheaded the successful introduction of the long playing (LP) record before he retired as Columbia's chairman in 1951. James Conkling then became head of
Columbia Records. Also in 1951, Columbia severed its ties with the EMI-owned record label of the same name and began a UK distribution deal with Philips
Records, whereas Okeh Records continued to be distributed by EMI on the Columbia label.
</item 6>

<item 7>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 7>

<item 8>
Pedro Álvares Cabral
His fleet of 13 ships sailed far into the western Atlantic Ocean, perhaps intentionally, where he made landfall on what he initially assumed to be a large
island. As the new land was within the Portuguese sphere according to the Treaty of Tordesillas, Cabral claimed it for the Portuguese Crown. He explored the
coast, realizing that the large land mass was probably a continent, and dispatched a ship to notify King Manuel I of the new territory. The continent was South
America, and the land he had claimed for Portugal later came to be known as Brazil. The fleet reprovisioned and then turned eastward to resume the journey to
India.
</item 8>

<item 9>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 9>

<item 10>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 10>

<item 11>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 11>

<item 12>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 12>

<item 13>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 13>

<item 14>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 14>

<item 15>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 15>

<item 16>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 16>

<item 17>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 17>

<item 18>
Battle of Blood River
The Battle of Blood River (; ) is the name given for the battle fought between 470 Voortrekkers ("Pioneers"), led by Andries Pretorius, and an estimated "10,000
to 15,000" Zulu on the bank of the Ncome River on 16 December 1838, in what is today KwaZulu-Natal, South Africa. Casualties amounted to over 3,000 of King
Dingane's soldiers dead, including two Zulu princes competing with Prince Mpande for the Zulu throne. Three Pioneer commando members were lightly wounded,
including Pretorius.
</item 18>

<item 19>
Graeme Goodall
Graeme Goodall (1932 – 3 December 2014) was an Australian recording engineer and record label owner who was a key figure in the early days of Jamaica's
recording industry, constructing several of the Island's studios, co-founding Island Records, and operating other labels in the United Kingdom releasing
Jamaican music.
</item 19>

<item 20>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 20>
=== END ITEM id=eee0a992338e3dd2 ===

=== ITEM id=32081e1ae8af0c14 ===
Gold sentences and facts:
Sentence 0: The Apostolic sees claim to have been founded by one or more of the apostles of Jesus, who are said to have dispersed from Jerusalem sometime after the crucifixion of Jesus, c. 26 -- 36, perhaps following the Great Commission. Early Christians gathered in small private homes, known as house churches, but a city's whole Christian community would also be called a church -- the Greek noun ἐκκλησία literally means assembly, gathering, or congregation but is translated as church in most English translations of the New Testament.
  Fact 0.0: The Apostolic sees claim to have been founded by one or more of the apostles of Jesus.
  Fact 0.1: The apostles are said to have dispersed from Jerusalem sometime after the crucifixion of Jesus, c. 26 -- 36.
  Fact 0.2: The dispersal of the apostles perhaps followed the Great Commission.
  Fact 0.3: Early Christians gathered in small private homes, known as house churches.
  Fact 0.4: A city's whole Christian community would also be called a church.
  Fact 0.5: The Greek noun ἐκκλησία literally means assembly, gathering, or congregation.
  Fact 0.6: The Greek noun ἐκκλησία is translated as church in most English translations of the New Testament.
Sentence 1: Al - Aqsa Mosque (Arabic: المسجد الاقصى ‎ ‎ Al - Masjid al - 'Aqṣā, IPA: (ʔælˈmæsdʒɪd ælˈʔɑqsʕɑ) (listen), ``the Farthest Mosque ''), also known as Al - Aqsa and Bayt al - Maqdis, is the third holiest site in Islam and is located in the Old City of Jerusalem. Whilst the entire site on which the silver - domed mosque sits, along with the Dome of the Rock, seventeen gates, and four minarets, was itself historically known as the Al - Aqsa Mosque, today a narrower definition prevails, and the wider compound is usually referred to as al - Haram ash - Sharif (`` the Noble Sanctuary''), or the Temple Mount, the holiest site in Judaism. Muslims believe that Muhammad was transported from the Sacred Mosque in Mecca to al - Aqsa during the Night Journey. Islamic tradition holds that Muhammad led prayers towards this site until the seventeenth month after the emigration, when God directed him to turn towards the Kaaba.
  Fact 1.0: Al-Aqsa Mosque is also known as Al-Aqsa and Bayt al-Maqdis.
  Fact 1.1: The Arabic name of Al-Aqsa Mosque, المسجد الاقصى, means 'the Farthest Mosque'.
  Fact 1.2: Al-Aqsa Mosque is the third holiest site in Islam.
  Fact 1.3: Al-Aqsa Mosque is located in the Old City of Jerusalem.
  Fact 1.4: The entire site on which the silver-domed mosque sits, along with the Dome of the Rock, seventeen gates, and four minarets, was historically known as the Al-Aqsa Mosque.
  Fact 1.5: Today a narrower definition of Al-Aqsa Mosque prevails.
  Fact 1.6: The wider compound is usually referred to as al-Haram ash-Sharif (the Noble Sanctuary), or the Temple Mount.
  Fact 1.7: The Temple Mount is the holiest site in Judaism.
  Fact 1.8: Muslims believe that Muhammad was transported from the Sacred Mosque in Mecca to al-Aqsa during the Night Journey.
  Fact 1.9: Islamic tradition holds that Muhammad led prayers towards al-Aqsa until the seventeenth month after the emigration.
  Fact 1.10: Islamic tradition holds that God then directed Muhammad to turn towards the Kaaba.
Sentence 2: Vasilopita (, "Vasilópita", lit. '(St.) Basil-pie' or 'king pie', see below) is a New Year's Day bread or cake in Greece and many other areas in eastern Europe and the Balkans which contains a hidden coin or trinket which gives good luck to the receiver, like the Western European king cake. It is associated with Saint Basil's day, January 1, in most of Greece, but in some regions, the traditions surrounding a cake with a hidden coin are attached to Epiphany or to Christmas. It is made of a variety of dough, depending on regional and family tradition, including tsoureki. In some families, instead of dough, it is made from a custard base called galatopita (literally milk-pita). The pie is also known as Chronópita (Χρονόπιτα  χρόνος: "chrónos ⇨ time/year" + πίτα: "píta ⇨ pie"), meaning New Year's Pie.
  Fact 2.0: Vasilopita is a New Year's Day bread or cake in Greece and many other areas in eastern Europe and the Balkans.
  Fact 2.1: Vasilopita contains a hidden coin or trinket which gives good luck to the receiver.
  Fact 2.2: Vasilopita is like the Western European king cake.
  Fact 2.3: Vasilopita literally means '(St.) Basil-pie' or 'king pie'.
  Fact 2.4: Vasilopita is associated with Saint Basil's day, January 1, in most of Greece.
  Fact 2.5: In some regions, the traditions surrounding a cake with a hidden coin are attached to Epiphany or to Christmas.
  Fact 2.6: Vasilopita is made of a variety of dough, depending on regional and family tradition, including tsoureki.
  Fact 2.7: In some families, Vasilopita is made from a custard base called galatopita instead of dough.
  Fact 2.8: Galatopita literally means milk-pita.
  Fact 2.9: Vasilopita is also known as Chronópita.
  Fact 2.10: Chronópita combines 'chrónos' (time/year) and 'píta' (pie).
  Fact 2.11: Chronópita means New Year's Pie.

Retrieved items:
<item 1>
Mary, mother of Jesus
Ephesus is a cultic centre of Mary, the site of the first Church dedicated to her and the rumoured place of her death. Ephesus was previously a centre for
worship of Artemis a virgin goddess. The Temple of Artemis at Ephesus being regarded as one of the Seven Wonders of the Ancient World The cult of Mary was
furthered by Queen Theodora in the 6th Century. According to William E. Phipps, in the book Survivals of Roman Religion "Gordon Laing argues convincingly that
the worship of Artemis as both virgin and mother at the grand Ephesian temple contributed to the veneration of Mary."
</item 1>

<item 2>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 2>

<item 3>
Dome of the Rock
It was initially completed in 691 CE at the order of Umayyad Caliph Abd al - Malik during the Second Fitna, built on the site of the Roman temple of Jupiter
Capitolinus, which had in turn been built on the site of the Second Jewish Temple, destroyed during the Roman Siege of Jerusalem in 70 CE. The original dome
collapsed in 1015 and was rebuilt in 1022 -- 23. The Dome of the Rock is in its core one of the oldest extant works of Islamic architecture.
</item 3>

<item 4>
Mosaic
In the following century Ravenna, the capital of the Western Roman Empire, became the center of late Roman mosaic art (see details in Ravenna section). Milan
also served as the capital of the western empire in the 4th century. In the St Aquilinus Chapel of the Basilica of San Lorenzo, mosaics executed in the late 4th
and early 5th centuries depict Christ with the Apostles and the Abduction of Elijah; these mosaics are outstanding for their bright colors, naturalism and
adherence to the classical canons of order and proportion. The surviving apse mosaic of the Basilica of Sant'Ambrogio, which shows Christ enthroned between
Saint Gervasius and Saint Protasius and angels before a golden background date back to the 5th and to the 8th century, although it was restored many times
later. The baptistery of the basilica, which was demolished in the 15th century, had a vault covered with gold-leaf tesserae, large quantities of which were
found when the site was excavated.
</item 4>

<item 5>
St. Peter's Basilica
Old St. Peter's Basilica was the 4th - century church begun by the Emperor Constantine the Great between 319 and 333 AD. It was of typical basilical form, a
wide nave and two aisles on each side and an apsidal end, with the addition of a transept or bema, giving the building the shape of a tau cross. It was over
103.6 metres (340 ft) long, and the entrance was preceded by a large colonnaded atrium. This church had been built over the small shrine believed to mark the
burial place of St. Peter. It contained a very large number of burials and memorials, including those of most of the popes from St. Peter to the 15th century.
Like all of the earliest churches in Rome, both this church and its successor had the entrance to the east and the apse at the west end of the building. Since
the construction of the current basilica, the name Old St. Peter's Basilica has been used for its predecessor to distinguish the two buildings.
</item 5>

<item 6>
Al-Aqsa Mosque
Al - Aqsa Mosque (Arabic: المسجد الاقصى ‎ ‎ Al - Masjid al - 'Aqṣā, IPA: (ʔælˈmæsdʒɪd ælˈʔɑqsʕɑ) (listen), ``the Farthest Mosque ''), also known as Al - Aqsa
and Bayt al - Maqdis, is the third holiest site in Islam and is located in the Old City of Jerusalem. Whilst the entire site on which the silver - domed mosque
sits, along with the Dome of the Rock, seventeen gates, and four minarets, was itself historically known as the Al - Aqsa Mosque, today a narrower definition
prevails, and the wider compound is usually referred to as al - Haram ash - Sharif (`` the Noble Sanctuary''), or the Temple Mount, the holiest site in Judaism.
Muslims believe that Muhammad was transported from the Sacred Mosque in Mecca to al - Aqsa during the Night Journey.
</item 6>

<item 7>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 7>

<item 8>
Al-Aqsa Mosque
Islamic tradition holds that Muhammad led prayers towards this site until the seventeenth month after the emigration, when God directed him to turn towards the
Kaaba.
</item 8>

<item 9>
Pantheon, Rome
The Pantheon (/ ˈpænθiən / or US: / ˈpænθiɒn /; Latin: Pantheum, from Greek Πάνθειον Pantheion, ``(temple) of all the gods '') is a former Roman temple, now a
church, in Rome, Italy, on the site of an earlier temple commissioned by Marcus Agrippa during the reign of Augustus (27 BC -- 14 AD). The present building was
completed by the emperor Hadrian and probably dedicated about 126 AD. He retained Agrippa's original inscription, which has caused confusion over its date of
construction as the original Pantheon burned down, so it is not certain when the present one was built.
</item 9>

<item 10>
Monastery of the Virgins
The Monastery of the Virgins is a structure uncovered during Benjamin Mazar's excavations south of Jerusalem's Temple Mount. The large number of Christian
religious finds from the site have prompted its identification with a monastery described by a pilgrim, Theodosius the archdeacon, in his "De Situ Terrae
Sanctae", a work of the early 6th century. The building was constructed in the 4th century on the remains of an earlier Herodian building identified with the
Second Temple courthouse, and was destroyed during the Persian sack of Jerusalem in 614.
</item 10>
=== END ITEM id=32081e1ae8af0c14 ===

=== ITEM id=fda674beb9a298c9 ===
Gold sentences and facts:
Sentence 0: The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing urban middle-class, under the long leadership of William Ewart Gladstone.
  Fact 0.0: The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century.
  Fact 0.1: In the late 1820s, disputes over political reform broke up the Pittite grouping.
  Fact 0.2: A government led by the Duke of Wellington collapsed amidst dire election results.
  Fact 0.3: Following this disaster, Robert Peel set about assembling a new coalition of forces.
  Fact 0.4: Peel issued the Tamworth Manifesto in 1834.
  Fact 0.5: The Tamworth Manifesto set out the basic principles of Conservatism.
  Fact 0.6: The basic principles of Conservatism include the necessity of reform in specific cases in order to survive.
  Fact 0.7: The basic principles of Conservatism include an opposition to unnecessary change.
  Fact 0.8: The Tamworth Manifesto warned that unnecessary change could lead to 'a perpetual vortex of agitation'.
  Fact 0.9: The Whigs, free trade Tory followers of Robert Peel, and independent Radicals formed the Liberal Party under Lord Palmerston in 1859.
  Fact 0.10: The Liberal Party transformed into a party of the growing urban middle-class under the long leadership of William Ewart Gladstone.
Sentence 1: Peel was the second son of Arthur Peel, 1st Viscount Peel, Speaker of the House of Commons and the youngest son of Prime Minister Sir Robert Peel, Bt. His mother was Adelaide, daughter of William Stratford Dugdale. Peel sat as Member of Parliament for Uxbridge bretween 1918 and 1922. He was also a Colonel in the British Army. In 1936 he was created a Baronet, of Eyeworth in the County of Bedford.
  Fact 1.0: Peel was the second son of Arthur Peel, 1st Viscount Peel.
  Fact 1.1: Arthur Peel was Speaker of the House of Commons.
  Fact 1.2: Arthur Peel was the youngest son of Prime Minister Sir Robert Peel, Bt.
  Fact 1.3: Peel's mother was Adelaide, daughter of William Stratford Dugdale.
  Fact 1.4: Peel sat as Member of Parliament for Uxbridge between 1918 and 1922.
  Fact 1.5: Peel was also a Colonel in the British Army.
  Fact 1.6: In 1936 Peel was created a Baronet, of Eyeworth in the County of Bedford.

Retrieved items:
<item 1>
Police
Peel, widely regarded as the father of modern policing, was heavily influenced by the social and legal philosophy of Jeremy Bentham, who called for a strong and
centralized, but politically neutral, police force for the maintenance of social order, for the protection of people from crime and to act as a visible
deterrent to urban crime and disorder. Peel decided to standardise the police force as an official paid profession, to organise it in a civilian fashion, and to
make it answerable to the public.
</item 1>

<item 2>
Sidney Peel
Peel was the second son of Arthur Peel, 1st Viscount Peel, Speaker of the House of Commons and the youngest son of Prime Minister Sir Robert Peel, Bt. His
mother was Adelaide, daughter of William Stratford Dugdale. Peel sat as Member of Parliament for Uxbridge bretween 1918 and 1922. He was also a Colonel in the
British Army. In 1936 he was created a Baronet, of Eyeworth in the County of Bedford.
</item 2>

<item 3>
Political party
The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this
grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new
coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform
in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade
Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing
urban middle-class, under the long leadership of William Ewart Gladstone.
</item 3>

<item 4>
Rhoda Delaval
Rhoda Delaval was born on 1 July 1725 to Captain Francis Blake Delaval (the elder) and Rhoda Apreece and baptized at St George's, Hanover Square in London on 22
July 1725. She was their oldest daughter of 12 children. Her siblings were Anne Hussey, Mary Elizabeth, Sarah, Robert, George, Henry, Ralph, Francis, Edward,
Thomas, John. Two years after her birth, her brother, Sir Francis Blake Delaval (the younger) (1727–1771) was born. A brother George, who died as a young adult,
also pursued the art of painting with her instructor, Arthur Pond. She was known to be a talented, beautiful woman. One of her sisters was Sarah, Countess of
Mexborough.
</item 4>

<item 5>
John Darling and Son
John Darling and Son was an Australian wheat merchant and flour milling company founded in Adelaide, South Australia, for many years the largest in Australia.
It was founded by John Darling Sr. (1831–1905), a businessman of Scottish origin, and Member of Parliament for 25 years. He was succeeded by his eldest son,
John Darling, Jr. (1852–1914), also a Member of Parliament, then by Harold Gordon Darling. It was registered as a private company in Victoria in 1953 with three
directors: Norman Darling, Leonard Darling, and Leonard Gordon Darling.
</item 5>

<item 6>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 6>

<item 7>
William Yates Peel
Peel was the second son of Sir Robert Peel, 1st Baronet, and his first wife Ellen (née Yates). He was the younger brother of Prime Minister Sir Robert Peel, 2nd
Baronet, and the elder brother of Jonathan Peel. He was educated at Harrow and St John's College, Cambridge. Peel sat as Member of Parliament for Bossiney from
1817 to 1818, for Tamworth from 1818 to 1830, 1835 to 1837 and in 1847, for Yarmouth from 1830 to 1831 and for Cambridge University from 1831 to 1832 and served
under the Duke of Wellington as Under-Secretary of State for the Home Department from 1828 to 1830 and as a Lord of the Treasury under Wellington in 1830 and
again under his brother Sir Robert Peel from 1834 to 1835. In 1834 he was admitted to the Privy Council.
</item 7>

<item 8>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 8>

<item 9>
Sarah Burney
Sarah Harriet Burney (29 August 1772 – 8 February 1844) was an English novelist, the daughter of musicologist and composer Charles Burney, and half-sister of
the novelist and diarist Frances Burney (Madame d'Arblay). She had some intermittent success with her novels.
</item 9>

<item 10>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 10>
=== END ITEM id=fda674beb9a298c9 ===

=== ITEM id=509ec1365d67a9f7 ===
Gold sentences and facts:
Sentence 0: Be the One is the second studio album by Jackie Jackson, released on September 9, 1989. The musicians included Paul Jackson, Jr., Jeff Lorber, Robert Brookins and Gerald Albright.
  Fact 0.0: Be the One is the second studio album by Jackie Jackson.
  Fact 0.1: Be the One was released on September 9, 1989.
  Fact 0.2: The musicians on Be the One included Paul Jackson, Jr.
  Fact 0.3: The musicians on Be the One included Jeff Lorber.
  Fact 0.4: The musicians on Be the One included Robert Brookins.
  Fact 0.5: The musicians on Be the One included Gerald Albright.
Sentence 1: Jackie Jackson is the self-titled debut album from Jackie Jackson, the eldest member of The Jackson 5, released on Motown Records. It was arranged by Eddy Manson, Gene Page and The Corporation.
  Fact 1.0: Jackie Jackson is the self-titled debut album by Jackie Jackson.
  Fact 1.1: Jackie Jackson, the artist of the self-titled album, is the eldest member of The Jackson 5.
  Fact 1.2: The Jackie Jackson album was released on Motown Records.
  Fact 1.3: The Jackie Jackson album was arranged by Eddy Manson.
  Fact 1.4: The Jackie Jackson album was arranged by Gene Page.
  Fact 1.5: The Jackie Jackson album was arranged by The Corporation.

Retrieved items:
<item 1>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 1>

<item 2>
The X Factor (British series 7)
For their qualifying song, and their first as a group, at judges' houses, One Direction sang an acoustic version of ``Torn ''. In week 1 of the live shows, they
performed`` Viva la Vida'' and were safe for the week. Week 2 was ``Musical Heroes ''and One Direction sang`` My Life Would Suck Without You'', which received
positive comments from the judges; Minogue called them ``five heartthrobs ''and praised their performance, Cole called them`` cute'', and Cowell said ``You are
the most exciting pop band in the country right now. ''They sang`` Nobody Knows'' in week 3 and ``Total Eclipse of the Heart ''in week 4. In week 4, girl band
Belle Amie were eliminated, leaving One Direction as Cowell's last remaining act. They sang`` Kids in America'' in week 5, ``Something About the Way You Look
Tonight ''in week 6, and`` All You Need Is Love'' in week 7. They were safe each week, never once being in the bottom two.
</item 2>

<item 3>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 3>

<item 4>
You're Still the One
It depicts Twain on a beach at night and features model John Devoe, who later appeared in her video for ``That Do n't Impress Me Much ''. The video received
heavy rotation, it was Twain's first video to be played on non-country - specific stations such as MTV, VH1, and MuchMusic. The video won awards at the
Billboard Music Video Awards, VH1 Viewer's Choice Awards, and was nominated for an MTV Video Music Award. Two versions of the video were made, one with the
'Original Album Version', released to country channels, and the 'International Version' released to pop and international stations. The 'International Version'
of the video is available on Twain's DVD The Platinum Collection.
</item 4>

<item 5>
The One (video)
Michael Jackson The One is the DVD release of a CBS special that aired in January 2004. Released by Epic Records, it includes interviews with other celebrities
about Jackson's influence on music and pop culture, and also contains clips from Jackson's previous music videos. It was certified Gold in the US five months
after release, with shipments amassing 50,000 units by that point. The certification body of the US—the RIAA—recognizes the DVD as an official Michael Jackson
production. It was also released on Video CD format, in several Asian countries such as India and Thailand.
</item 5>

<item 6>
The X Factor (British series 7)
They were safe each week, never once being in the bottom two. For weeks 8 and 9, they performed ``Summer of 69 ''and`` You Are So Beautiful'' in week 8 and
``Only Girl (in the World) ''and`` Chasing Cars'' in week 9. They were safe both times, making it to the final live show, being the first ever manufactured
group to do so. In week 10, they performed ``Your Song ''. After performing`` Torn'' in the final, One Direction finished in third place behind runner - up
Rebecca Ferguson and winner Matt Cardle.
</item 6>

<item 7>
2 of One
2 of One is a video album by the American thrash metal band Metallica. It was released on June 6, 1989, through Elektra Entertainment and features two versions
of the group's first music video "One", from its fourth studio album "...And Justice for All". The music video was directed by Bill Pope and Michael Salomon and
was filmed in Los Angeles, California.
</item 7>

<item 8>
Just One Last Time
"Just One Last Time" is a song performed by French DJ and music producer David Guetta, featuring vocals from Swedish vocal duo Taped Rai. The track was released
as the second single from the re-release of "Nothing but the Beat", 2.0, and serves as the album's eighth single overall. The song was released via digital
download on November 15, 2012, and was released as a CD single on February 8, 2013. The song is used as the theme song for the film "A Good Day to Die Hard"
(2013).
</item 8>

<item 9>
Don't Stop Believin'
``Do n't Stop Believin '''was recorded by the cast of American television series, Glee. It is the first single released from the soundtrack of the series, Glee:
The Music, Volume 1 and was performed on the first episode of the initial season,`` Pilot''. A portion of the song was performed again in the episode ``The
Rhodes Not Taken ''. A second version was performed by the cast in the first season's finale episode,`` Journey to Regionals'', for the glee club's Regionals
competition; it is included in the EP soundtrack, Glee: The Music, Journey to Regionals. A third version was performed by Lea Michele as Rachel Berry in the
nineteenth episode of the fourth season of the show, ``Sweet Dreams ''; it was released as a single April 23, 2013. A fourth version was performed in the 2014
episode`` New Directions''. The Glee arrangement was adapted from Petra Haden's version. The ``Regionals Version ''earned a nomination for Grammy Award for Best
Pop Performance by a Duo or Group with Vocals for the 2011 ceremony.
</item 9>

<item 10>
Be the One (album)
Be the One is the second studio album by Jackie Jackson, released on September 9, 1989. The musicians included Paul Jackson, Jr., Jeff Lorber, Robert Brookins
and Gerald Albright.
</item 10>
=== END ITEM id=509ec1365d67a9f7 ===

=== ITEM id=535230fb7fab1dc8 ===
Gold sentences and facts:
Sentence 0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 0.0: Casa Loma is Spanish for 'Hill House'.
  Fact 0.1: Casa Loma is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 0.2: Casa Loma is now a historic house museum and landmark.
  Fact 0.3: Casa Loma was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt.
  Fact 0.4: The architect of Casa Loma was E. J. Lennox.
  Fact 0.5: E. J. Lennox designed several other city landmarks.
  Fact 0.6: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
Sentence 1: The Speckless Sky is an album by Jane Siberry. It was Siberry's highest-charting album on the Canadian charts and contains her biggest Top 40 hit, "One More Colour". The album's second single, "Map of the World (Part II)", was also a hit on Canada's adult contemporary charts.
  Fact 1.0: The Speckless Sky is an album by Jane Siberry.
  Fact 1.1: The Speckless Sky is Siberry's highest-charting album on the Canadian charts.
  Fact 1.2: The Speckless Sky contains Siberry's biggest Top 40 hit, 'One More Colour'.
  Fact 1.3: The second single from The Speckless Sky, 'Map of the World (Part II)', was also a hit on Canada's adult contemporary charts.
Sentence 2: Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto who has worked with artists like Nelly Furtado, Tori Amos and Jane Siberry. Fusing acoustic and electronic elements, his work is identifiable for its signature "warm" piano sound and live strings mixed with filtered synthesizers and other electronic manipulations . Besides production, Bradley is a solo recording artist. His debut album 'Deep Freeze' was released on UMI Records in 2006.
  Fact 2.0: Gavin Bradley is an award-winning Canadian singer-songwriter.
  Fact 2.1: Gavin Bradley is a producer based in Toronto.
  Fact 2.2: Gavin Bradley has worked with artists like Nelly Furtado, Tori Amos and Jane Siberry.
  Fact 2.3: Gavin Bradley's work fuses acoustic and electronic elements.
  Fact 2.4: Gavin Bradley's work is identifiable for its signature 'warm' piano sound and live strings mixed with filtered synthesizers and other electronic manipulations.
  Fact 2.5: Besides production, Gavin Bradley is a solo recording artist.
  Fact 2.6: Gavin Bradley's debut album, 'Deep Freeze', was released on UMI Records in 2006.

Retrieved items:
<item 1>
Castle on the Hill
``Castle on the Hill ''Single by Ed Sheeran from the album ÷ Released 6 January 2017 (2017 - 01 - 06) Format Digital download Recorded 2016 Genre Folk - pop pop
rock Length 4: 21 Label Asylum Atlantic Songwriter (s) Ed Sheeran Benjamin Levin Producer (s) Ed Sheeran Benny Blanco Ed Sheeran singles chronology`` Lay It All
on Me'' (2015) ``Castle on the Hill ''(2017)`` Shape of You'' (2017) ``Lay It All on Me ''(2015)`` Castle on the Hill'' (2017) ``Shape of You ''(2017) Music
video`` Castle on the Hill'' on YouTube
</item 1>

<item 2>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 2>

<item 3>
Landesmuseum Württemberg
The museum's main location is the Old Castle in Stuttgart. The nearby granary and the cellar of the New Castle also contain parts of the collections as well as
Waldenbuch Castle outside of Stuttgart.
</item 3>

<item 4>
The Speckless Sky
The Speckless Sky is an album by Jane Siberry. It was Siberry's highest-charting album on the Canadian charts and contains her biggest Top 40 hit, "One More
Colour". The album's second single, "Map of the World (Part II)", was also a hit on Canada's adult contemporary charts.
</item 4>

<item 5>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 5>

<item 6>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 6>

<item 7>
Skendleby
Skendleby is a small village and civil parish in the East Lindsey district of Lincolnshire, England. It is situated near to the A158 and lies east from the
county town Lincoln, and about north-east from the town of Spilsby. The village stands near the south-eastern edge of the Lincolnshire Wolds.
</item 7>

<item 8>
Katzenstein Castle
Katzenstein Castle is one of the oldest remaining Hohenstaufen castles in Germany. It is located in a borough that shares its name with the castle in the
Dischingen municipality of the Heidenheim district of Baden-Württemberg. The castle is open to visitors and contains several dining rooms as well as hotel
rooms.
</item 8>

<item 9>
Castle Rock (TV series)
Castle Rock is an upcoming American psychological horror web television series based on the stories of Stephen King, intertwining characters and themes from the
fictional town of Castle Rock. It is set to premiere in mid-2018 on Hulu.
</item 9>

<item 10>
Sky Mirror
Sky Mirror is a public sculpture by artist Anish Kapoor. Commissioned by the Nottingham Playhouse, it is installed outside the theatre in Wellington Circus,
Nottingham, England. "Sky Mirror" is a -wide concave dish of polished stainless steel weighing and angled up towards the sky. Its surface reflects the
ever-changing environment.
</item 10>

<item 11>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 11>

<item 12>
Pidhirtsi Castle
Pidhirtsi Castle (; ) is a residential castle-fortress located in the village of Pidhirtsi in Lviv Oblast (province) western Ukraine, located eighty kilometers
east of Lviv. It was constructed by Guillaume Le Vasseur de Beauplan between 1635–1640 by order of the Polish-Lithuanian Commonwealth's Grand Crown Hetman
Stanisław Koniecpolski, on the place of the older fortress. The castle was then part of the Kingdom of Poland and it is regarded as the most valuable of
palace-garden complexes in the eastern borderlands (Kresy Wschodnie) of the former Polish-Lithuanian Commonwealth.
</item 12>

<item 13>
A Perfect Sky
"A Perfect Sky" is Bonnie Pink's twenty-fifth single and first from the album "Thinking Out Loud". The single was released under the Warner Music Japan label on
June 28, 2006.
</item 13>

<item 14>
Debussy Heights
Debussy Heights is a minor mountain range rising to (at Ravel Peak) east of Mozart Ice Piedmont in the north part of Alexander Island, Antarctica. The feature
was first spotted and mapped, from air photos taken by the Ronne Antarctic Research Expedition, 1947–48, by D. Searle of the Falkland Islands Dependencies
Survey in 1960, and was named by the UK Antarctic Place-Names Committee after Claude Debussy, the French composer (1862-1918).
</item 14>

<item 15>
Krimulda Castle
The Krimulda Castle () is located just outside Sigulda, Sigulda municipality, Latvia and is a tourist attraction. The castle dates from the 14th century and was
destroyed in a war in 1601.
</item 15>

<item 16>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 16>

<item 17>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 17>

<item 18>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 18>

<item 19>
Bluebeard's Castle
Bluebeard's Castle (; literally: "The Blue-Bearded Duke's Castle") is a one-act expressionist opera by Hungarian composer Béla Bartók. The libretto was written
by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by Charles Perrault. The
opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard (), and his new wife Judith (); the two have just eloped and
Judith is coming home to Bluebeard's castle for the first time.
</item 19>

<item 20>
San Pietro in Ciel d'Oro
San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in
the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick,
with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which
lies before its façade.
</item 20>
=== END ITEM id=535230fb7fab1dc8 ===
