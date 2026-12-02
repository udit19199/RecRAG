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

=== ITEM id=31a9e19cdc5474e3 ===
Gold sentences and facts:
Sentence 0: Group 3 in the periodic table Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium Aluminium Silicon Phosphorus Sulfur Chlorine Argon Potassium Calcium Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton Rubidium Strontium Yttrium Zirconium Niobium Molybdenum Technetium Ruthenium Rhodium Palladium Silver Cadmium Indium Tin Antimony Tellurium Iodine Xenon Caesium Barium Lanthanum Cerium Praseodymium Neodymium Promethium Samarium Europium Gadolinium Terbium Dysprosium Holmium Erbium Thulium Ytterbium Lutetium Hafnium Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold Mercury ( element ) Thallium Lead Bismuth Polonium Astatine Radon Francium Radium Actinium Thorium Protactinium Uranium Neptunium Plutonium Americium Curium Berkelium Californium Einsteinium Fermium Mendelevium Nobelium Lawrencium Rutherfordium Dubnium Seaborgium Bohrium Hassium Meitnerium Darmstadtium Roentgenium Copernicium Nihonium Flerovium Moscovium Livermorium Tennessine Oganesson alkaline earth metals ← → group 4 IUPAC group number Name by element scandium group CAS group number ( US , pattern A-B-A ) IIIB old IUPAC number ( Europe , pattern A-B ) IIIA ↓ Period Scandium ( Sc ) 21 Transition metal 5 Yttrium ( Y ) 39 Transition metal 6 Lanthanum ( La * ) 57 Lanthanide 7 Actinium ( Ac * ) 89 Actinide * Whether the elements lutetium ( Lu ) and lawrencium ( Lr ) , in period 6 and 7 , are in group 3 is disputed . The grouping used in this article places La and Ac in group 3 , which is the most common form . For other groupings , see group 3 borders . Legend primordial element synthetic element Atomic number color : black = solid
  Fact 0.0: The periodic table has a group 3.
  Fact 0.1: The text lists the element names from Hydrogen through Oganesson.
  Fact 0.2: The text mentions alkaline earth metals.
  Fact 0.3: The article's grouping places lanthanum (La) and actinium (Ac) in group 3.
  Fact 0.4: The article says placing La and Ac in group 3 is the most common form.
  Fact 0.5: Scandium (Sc) has atomic number 21 and is a transition metal.
  Fact 0.6: Yttrium (Y) has atomic number 39, is in period 5, and is a transition metal.
  Fact 0.7: Lanthanum (La) has atomic number 57, is in period 6, and is a lanthanide.
  Fact 0.8: Actinium (Ac) has atomic number 89, is in period 7, and is an actinide.
  Fact 0.9: Whether lutetium (Lu) and lawrencium (Lr), in periods 6 and 7, are in group 3 is disputed.
  Fact 0.10: For other groupings, the article refers readers to group 3 borders.
  Fact 0.11: The scandium group has CAS group number IIIB (US pattern A-B-A).
  Fact 0.12: The scandium group has old IUPAC number IIIA (Europe pattern A-B).
  Fact 0.13: The article has a legend distinguishing primordial elements and synthetic elements.
  Fact 0.14: The article has a legend for atomic number colors, where black means solid.

Retrieved items:
<item 1>
Group 3 element
Three group 3 elements occur naturally , scandium , yttrium , and either lanthanum or lutetium . Lanthanum continues the trend started by two lighter members in
general chemical behavior , while lutetium behaves more similarly to yttrium . While the choice of lutetium would be in accordance with the trend for period 6
transition metals to behave more similarly to their upper periodic table neighbors , the choice of lanthanum is in accordance with the trends in the s - block ,
which the group 3 elements are chemically more similar to . They all are silvery - white metals under standard conditions . The fourth element , either actinium
or lawrencium , has only radioactive isotopes . Actinium , which occurs only in trace amounts , continues the trend in chemical behavior for metals that form
tripositive ions with a noble gas configuration ; synthetic lawrencium is calculated and partially shown to be more similar to lutetium and yttrium . So far ,
no experiments have been conducted to synthesize any element that could be the next group 3 element .
</item 1>

<item 2>
Group 3 element
in period 6 and 7 , are in group 3 is disputed . The grouping used in this article places La and Ac in group 3 , which is the most common form . For other
groupings , see group 3 borders . Legend primordial element synthetic element Atomic number color : black = solid Group 3 is a group of elements in the periodic
table . This group , like other d - block groups , should contain four elements , but it is not agreed what elements belong in the group . Scandium ( Sc ) and
yttrium ( Y ) are always included , but the other two spaces are usually occupied by lanthanum ( La ) and actinium ( Ac ) , or by lutetium ( Lu ) and lawrencium
( Lr ) ; less frequently , it is considered the group should be expanded to 32 elements ( with all the lanthanides and actinides included ) or contracted to
contain only scandium and yttrium . When the group is understood to contain all of the lanthanides , its trivial name is the rare - earth metals .
</item 2>

<item 3>
Group 3 element
Characteristics ( edit ) Chemical ( edit ) Electron configurations of the group 3 elements Z Element Electron configuration 21 scandium 2 , 8 , 9 , 2 39 yttrium
2 , 8 , 18 , 9 , 2 57 lanthanum 2 , 8 , 18 , 18 , 9 , 2 89 actinium 2 , 8 , 18 , 32 , 18 , 9 , 2 Like other groups , the members of this family show patterns in
their electron configurations , especially the outermost shells , resulting in trends in chemical behavior . However , lawrencium is an exception , since its
last electron is transferred to the 7p subshell due to relativistic effects . Most of the chemistry has been observed only for the first three members of the
group ; chemical properties of both actinium and especially lawrencium are not well - characterized . The remaining elements of the group ( scandium , yttrium ,
lutetium ) are reactive metals with high melting points ( 1541 ° C , 1526 ° C , 1652 ° C respectively ) .
</item 3>

<item 4>
Group 3 element
ISBN 0 - 19 - 850341 - 5 . Links to related articles ( edit ) ( hide ) Periodic table ( Large cells ) 5 6 7 8 9 10 11 12 13 14 15 16 17 18 He Li Be O Ne Na Mg
Al Si Cl Ar Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr 5 Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te Xe 6 Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm
Yb Lu Hf Ta Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn 7 Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og Alkali metal
Alkaline earth metal Lanthanide Actinide Transition metal Post - ​ transition metal Metalloid Reactive nonmetal Noble gas Unknown chemical properties Periodic
table Periodic table forms Standard 18 - column 18 - column ,
</item 4>

<item 5>
Group 3 element
Lanthanum and actinium are sometimes considered the remaining members of group 3 . In their most commonly encountered tripositive ion forms , these elements do
not possess any partially filled f - orbitals , thus continuing the scandium -- yttrium -- lanthanum -- actinium trend , in which all the elements have
relationship similar to that of elements of the calcium -- strontium -- barium -- radium series , the elements ' left neighbors in s - block . However ,
different behavior is observed in other d - block groups , especially in group 4 , in which zirconium , hafnium and rutherfordium share similar chemical
properties lacking a clear trend . It has however been argued that this is irrelevant because the principle of increasing basicity down the table is more
fundamental , and because the behavior of the group 3 elements is more similar to their s - block neighbors than their d - block neighbors . In other tables ,
lutetium and lawrencium are classified as the remaining members of group 3 . In these tables , lutetium and lawrencium end ( or sometimes succeed ) the
lanthanide and actinide series , respectively .
</item 5>

<item 6>
Group 3 element
^ Jump up to : Barbalace , Kenneth . `` Periodic Table of Elements '' . Environmental Chemistry.com . Retrieved 2007 - 04 - 14 . Jump up ^ `` WebElements
Periodic Table of the Elements '' . Webelements.com . Retrieved 2010 - 04 - 03 . Jump up ^ `` Periodic Table of the Elements '' . International Union of Pure
and Applied Chemistry ( IUPAC ) . Retrieved 2010 - 04 - 03 . ^ Jump up to : `` Visual Elements '' . Royal Society of Chemistry . Retrieved 4 July 2011 . Jump up
^ Dolg , Michael . `` Lanthanides and Actinides '' ( PDF ) . Max - Planck - Institut für Physik komplexer Systeme , Dresden , Germany . CLA01 . Retrieved 4 July
2011 . Jump up ^ IUPAC ( 2015 ) . `` The constitution of group 3 of the periodic table '' . Retrieved 2016 - 11 - 10 . Jump up ^ Greenwood , N.N.
</item 6>

<item 7>
Group 3 element
Group 3 element - wikipedia Group 3 element Jump to : navigation , search For the other group formerly named Group III ( boron group ) , see Group 13 element .
Group 3 in the periodic table Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium Aluminium Silicon Phosphorus Sulfur
Chlorine Argon Potassium Calcium Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton
Rubidium Strontium Yttrium Zirconium Niobium Molybdenum Technetium Ruthenium Rhodium Palladium Silver Cadmium Indium Tin Antimony Tellurium Iodine Xenon Caesium
Barium Lanthanum Cerium Praseodymium Neodymium Promethium Samarium Europium Gadolinium Terbium Dysprosium Holmium Erbium Thulium Ytterbium Lutetium Hafnium
Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold Mercury ( element ) Thallium Lead Bismuth Polonium Astatine Radon Francium Radium
</item 7>

<item 8>
Group 3 element
element ) Thallium Lead Bismuth Polonium Astatine Radon Francium Radium Actinium Thorium Protactinium Uranium Neptunium Plutonium Americium Curium Berkelium
Californium Einsteinium Fermium Mendelevium Nobelium Lawrencium Rutherfordium Dubnium Seaborgium Bohrium Hassium Meitnerium Darmstadtium Roentgenium Copernicium
Nihonium Flerovium Moscovium Livermorium Tennessine Oganesson alkaline earth metals ← → group 4 IUPAC group number Name by element scandium group CAS group
number ( US , pattern A-B-A ) IIIB old IUPAC number ( Europe , pattern A-B ) IIIA ↓ Period Scandium ( Sc ) 21 Transition metal 5 Yttrium ( Y ) 39 Transition
metal 6 Lanthanum ( La * ) 57 Lanthanide 7 Actinium ( Ac * ) 89 Actinide * Whether the elements lutetium ( Lu ) and lawrencium ( Lr ) , in period 6 and 7 , are
in group 3 is disputed .
</item 8>

<item 9>
Group 3 element
( 3d'4s2 ) Scandium and its analogous are the first d - elements of thair period i.e. they are the first whose d - subs - hell of the penultimate shell being to
be filled the presency of just one electron in the d - state accounts for the stabiliry oxidation state of III in scandium and its analogous . the stable
co-ordonationv number increases in the transition from scandium to yttrium and References ( edit ) Jump up ^ van der Krogt , Peter . `` 39 Yttrium --
Elementymology & Elements Multidict '' . Elements.vanderkrogt.net . Retrieved 2008 - 08 - 06 . Jump up ^ Emsley 2001 , p. 496 Jump up ^ Gadolin , Johan ( 1794 )
. `` Undersökning af en svart tung Stenart ifrån Ytterby Stenbrott i Roslagen '' . Kongl . Vetenskaps Academiens Nya Handlingar ( in Swedish ) . 15 : 137 -- 155
.
</item 9>

<item 10>
Group 3 element
Jump up ^ Greenwood , N.N. ; Harrington , T.J. ( 1973 ) . The chemistry of the transition elements . Oxford : Clarendon Press . p. 50 . ISBN 0 - 19 - 855435 - 4
. Jump up ^ Aylward , G. ; Findlay , T. ( 2008 ) . SI chemical data ( 6th ed . ) . Milton , Queensland : John Wiley & Sons . ISBN 978 - 0 - 470 - 81638 - 7 .
Jump up ^ Wiberg , N. ( 2001 ) . Inorganic Chemistry . San Diego : Academic Press . p. 119 . ISBN 0 - 12 - 352651 - 5 . Jump up ^ Wulfsberg , G. ( 2006 ) . ``
Periodic table : Trends in the properties of the elements '' . Encyclopedia of Inorganic Chemistry . New York : John Wiley & Sons . p. 3 .
</item 10>
=== END ITEM id=31a9e19cdc5474e3 ===

=== ITEM id=ca4d81b56bf073dd ===
Gold sentences and facts:
Sentence 0: The Osborne 1 is considered the first true mobile computer by most historians . Adam Osborne founded Osborne Computer and formed the Osborne 1 in 1981 . The Osborne 1 had a five - inch screen , incorporating a modem port , two 5 1 / 4 floppy drives , a big collection of bundled software applications , and a battery pack . The computer company was a failure and did not last for very long . Although it was large and heavy compared to today 's laptops , with a tiny 5 '' CRT monitor , it had a near - revolutionary impact on business , as professionals were able to take their computer and data with them for the first time . This and other `` luggables '' were inspired by what was probably the first portable computer , the Xerox NoteTaker . The Osborne was about the size of a portable sewing machine , and could be carried on commercial aircraft . The Osborne 1 weighed close to 11 kg and was priced at $1795 .
  Fact 0.0: The Osborne 1 is considered the first true mobile computer by most historians.
  Fact 0.1: Adam Osborne founded Osborne Computer.
  Fact 0.2: Adam Osborne formed the Osborne 1 in 1981.
  Fact 0.3: The Osborne 1 had a five-inch screen.
  Fact 0.4: The Osborne 1 incorporated a modem port.
  Fact 0.5: The Osborne 1 had two 5 1/4 floppy drives.
  Fact 0.6: The Osborne 1 came with a big collection of bundled software applications.
  Fact 0.7: The Osborne 1 had a battery pack.
  Fact 0.8: The Osborne Computer company was a failure.
  Fact 0.9: The Osborne Computer company did not last for very long.
  Fact 0.10: Compared to today's laptops, the Osborne 1 was large and heavy.
  Fact 0.11: The Osborne 1 had a tiny 5-inch CRT monitor.
  Fact 0.12: The Osborne 1 had a near-revolutionary impact on business.
  Fact 0.13: Professionals were able to take their computer and data with them for the first time because of the Osborne 1.
  Fact 0.14: Other 'luggables' were inspired by the Osborne 1.
  Fact 0.15: The Osborne 1 was inspired by what was probably the first portable computer, the Xerox NoteTaker.
  Fact 0.16: The Osborne was about the size of a portable sewing machine.
  Fact 0.17: The Osborne could be carried on commercial aircraft.
  Fact 0.18: The Osborne 1 weighed close to 11 kg.
  Fact 0.19: The Osborne 1 was priced at $1795.
Sentence 1: The portable micro computer the `` Portal '' of the French company R2E Micral CCMC officially appeared in September 1980 at the Sicob show in Paris . The Portal was a portable microcomputer designed and marketed by the studies and developments department of the French firm R2E Micral in 1980 at the request of the company CCMC specializing in payroll and accounting . It was based on an Intel 8085 processor , 8 - bit , clocked at 2 MHz . It was equipped with a central 64K byte Ram , a keyboard with 58 alpha numeric keys and 11 numeric keys ( separate blocks ) , a 32 - character screen , a floppy disk : capacity = 140 000 characters , of a thermal printer : speed = 28 characters / second , an asynchronous channel , a synchronous channel , a 220V power supply . Designed for an operating temperature of 15 ° C to 35 ° C , it weighed 12 kg and its dimensions were 45cm x 45cm x 15cm . It provided total mobility . Its operating system was Prologue .
  Fact 1.0: The portable micro computer the 'Portal' of the French company R2E Micral CCMC officially appeared in September 1980 at the Sicob show in Paris.
  Fact 1.1: The Portal was a portable microcomputer designed and marketed by the studies and developments department of the French firm R2E Micral in 1980.
  Fact 1.2: The Portal was designed at the request of the company CCMC, which specializes in payroll and accounting.
  Fact 1.3: The Portal was based on an Intel 8085 processor.
  Fact 1.4: The Portal's Intel 8085 processor was 8-bit and clocked at 2 MHz.
  Fact 1.5: The Portal was equipped with a central 64K byte RAM.
  Fact 1.6: The Portal had a keyboard with 58 alphanumeric keys and 11 numeric keys in separate blocks.
  Fact 1.7: The Portal had a 32-character screen.
  Fact 1.8: The Portal had a floppy disk with a capacity of 140 000 characters.
  Fact 1.9: The Portal had a thermal printer with a speed of 28 characters per second.
  Fact 1.10: The Portal had an asynchronous channel and a synchronous channel.
  Fact 1.11: The Portal required a 220V power supply.
  Fact 1.12: The Portal was designed for an operating temperature of 15 °C to 35 °C.
  Fact 1.13: The Portal weighed 12 kg.
  Fact 1.14: The Portal's dimensions were 45cm x 45cm x 15cm.
  Fact 1.15: The Portal provided total mobility.
  Fact 1.16: The Portal's operating system was Prologue.
Sentence 2: The first laptop in the modern form was the Grid Compass 1101 , designed by Bill Moggridge in 1979 -- 80 , and released in 1983 . Enclosed in a magnesium case , it introduced the now familiar clamshell design , in which the flat display folded shut against the keyboard . The computer could be run from batteries , and was equipped with a 320 × 200 - pixel electroluminescent display and 384 kilobyte bubble memory . It was not IBM - compatible , and its high price ( US $ 8,000 -- 10,000 ) limited it to specialized applications . However , it was used heavily by the U.S. military , and by NASA on the Space Shuttle during the 1980s . The GRiD 's manufacturer subsequently earned significant returns on its patent rights as its innovations became commonplace . GRiD Systems Corp. was later bought by the Tandy ( now RadioShack ) Corporation .
  Fact 2.0: The first laptop in the modern form was the Grid Compass 1101.
  Fact 2.1: The Grid Compass 1101 was designed by Bill Moggridge in 1979-80.
  Fact 2.2: The Grid Compass 1101 was released in 1983.
  Fact 2.3: The Grid Compass 1101 was enclosed in a magnesium case.
  Fact 2.4: The Grid Compass 1101 introduced the now familiar clamshell design, in which the flat display folded shut against the keyboard.
  Fact 2.5: The Grid Compass 1101 could be run from batteries.
  Fact 2.6: The Grid Compass 1101 had a 320 × 200-pixel electroluminescent display.
  Fact 2.7: The Grid Compass 1101 had 384 kilobyte bubble memory.
  Fact 2.8: The Grid Compass 1101 was not IBM-compatible.
  Fact 2.9: The Grid Compass 1101 had a high price of US $8,000-10,000, which limited it to specialized applications.
  Fact 2.10: The Grid Compass 1101 was used heavily by the U.S. military.
  Fact 2.11: The Grid Compass 1101 was used by NASA on the Space Shuttle during the 1980s.
  Fact 2.12: The GRiD manufacturer subsequently earned significant returns on its patent rights as its innovations became commonplace.
  Fact 2.13: GRiD Systems Corp. was later bought by the Tandy (now RadioShack) Corporation.

Retrieved items:
<item 1>
History of laptops
It was not IBM - compatible , and its high price ( US $ 8,000 -- 10,000 ) limited it to specialized applications . However , it was used heavily by the U.S.
military , and by NASA on the Space Shuttle during the 1980s . The GRiD 's manufacturer subsequently earned significant returns on its patent rights as its
innovations became commonplace . GRiD Systems Corp. was later bought by the Tandy ( now RadioShack ) Corporation . Dulmont Magnum / Kookaburra ( edit ) Main
article : Dulmont Magnum Another contender for the first true laptop was the Dulmont Magnum , designed Barry Wilkinson and Terry Crews Engineering Manager at
Dulmison in 1982 and released in Australia in 1983 It included an 80 × 8 display in a lid that closed against the keyboard . It was based on the MS - DOS
operating system and applications stored in ROM ( A :) and also supported removable modules in expansion slots ( B : and C :) that could be custom programmed
EPROM or standard word processing and spreadsheet applications .
</item 1>

<item 2>
History of laptops
Both had LCDs , and could connect to optional external printers . The Dulmont Magnum , launched internationally in 1984 , was an Australian portable similar in
layout to the Gavilan , which used the Intel 80186 processor . Kyotronic 85 ( edit ) The year 1983 also saw the launch of what was probably the biggest -
selling early laptop , the Kyocera Kyotronic 85 . Owing much to the design of the previous Epson HX - 20 , and although at first a slow seller in Japan , it was
quickly licensed by Tandy Corporation , Olivetti , and NEC , who recognised its potential and marketed it respectively as the TRS - 80 Model 100 line ( or Tandy
100 ) , Olivetti M - 10 , and NEC PC - 8201 . The machines ran on standard AA batteries . The Tandy 's built - in programs , including a BASIC interpreter , a
text editor , and a terminal program , were supplied by Microsoft , and was written in part by Bill Gates himself .
</item 2>

<item 3>
History of laptops
Despite previous attempts to launch small lightweight computers such as ultra-portable PC , the Eee was the first success story largely due to its low cost ,
small size , low weight and versatility . The term ' Netbook ' was later dubbed by Intel . Asus then extended the Eee line with models with features such as a 9
- inch screen and other brands , including Acer , MSI and Dell followed suit with similar devices , often built on the fledgling low - power Intel Atom
processor architecture . Smartbooks ( edit ) Main article : Smartbook In 2009 , Qualcomm introduced a new term `` smartbook '' , which stands for a hybrid
device between smartphone and laptop . See also ( edit ) Timeline of portable computers Portal laptop computer References ( edit ) Jump up ^ Bob Armstrong ,
http://cosy.com/language/cosyhard/cosyhard.htm Jump up ^ Japanese PCs ( 1984 ) ( 13 : 13 ) , Computer Chronicles Jump up ^ `` OLD-COMPUTERS.COM : The Museum ''
. Retrieved 11 August 2015 .
</item 3>

<item 4>
History of laptops
They also introduced the now - standard `` resume '' feature to DOS - based machines : the computer could be paused between sessions without having to be
restarted each time . U.S. Air Force ( edit ) The first laptops successful on a large scale came in large part due to a Request For Proposal ( RFP ) by the U.S.
Air Force in 1987 . This contract would eventually lead to the purchase of over 200,000 laptops . Competition to supply this contract was fiercely contested and
the major PC companies of the time ; IBM Corporation , To shins , Compaq , NEC , and Zenith Data Systems ( ZDS ) , rushed to develop laptops in an attempt to
win this deal . ZDS , which had earlier won a landmark deal with the IRS for its Z - 171 , was awarded this contract for its SupersPort series . The SupersPort
series was originally launched with an Intel 8086 processor , dual floppy disk drives , a backlit , blue and white STN LCD screen , and a NiCd battery pack .
Later models featured an Intel 80286 processor and a 20 MB hard disk drive .
</item 4>

<item 5>
History of laptops
Retrieved 11 August 2015 . Jump up ^ See TRS - 80 Model 100 / 102 at old-computers.com Jump up ^ `` Commodore SX - 64 Portable '' . Retrieved 11 August 2015 .
Jump up ^ `` Commodore SX - 64 portable computer '' . Retrieved 11 August 2015 . Jump up ^ `` World 's First Laptop PC '' . Toshiba Science Museum . Retrieved
21 May 2017 . Jump up ^ `` Business Desktops / Calcs '' . HP Computer Museum . Retrieved 7 April 2014 . Jump up ^ Lewis , Peter H. ( 23 October 1988 ) . `` THE
EXECUTIVE COMPUTER ; Compaq Finally Makes a Laptop '' . The New York Times . Jump up ^ Somerson , Paul ( July 1986 ) . `` Is It On Yet ? '' . PC . pp. 122 --
123 . Retrieved 9 January 2015 . Jump up ^ `` IBM Power Systems archived white papers '' . Retrieved 11 August 2015 .
</item 5>

<item 6>
History of laptops
WikiProject History of Science may be able to help recruit an expert . ( November 2008 ) ( Learn how and when to remove this template message ) Alan Kay with
his 1972 `` Dynabook '' prototype ( photo : 5 November 2008 in Mountain View , California ) History of computing Hardware Hardware before 1960 Hardware 1960s to
present Software Software Unix Free software and open - source software Computer science Artificial intelligence Compiler construction Computer science
Operating systems Programming languages Prominent pioneers Software engineering Modern concepts General - purpose CPUs Graphical user interface Internet Laptops
Personal computers Video games World Wide Web By country Bulgaria Poland Romania Soviet Bloc Soviet Union Yugoslavia Timeline of computing before 1950 1950 --
1979 1980 -- 1989 1990 -- 1999 2000 -- 2009 2010 -- 2019 more timelines ... The history of laptops describes the efforts in the 1970 s and 1980 s to build small
, portable personal computers that combine the components , inputs , outputs and capabilities of a desktop computer in a small chassis .
</item 6>

<item 7>
History of laptops
In lieu of a floppy or hard drive , it contained a 2 megabyte RAM drive , but this reduced its utility as well as its size . Although portable computers with
clamshell LCD screens already existed before it , the Ultralite was the first computer in a notebook form - factor . It was significantly smaller than all
portable computers that came before it . People can actually carry - it like a notebook and fold its clamshell LCD like a book cover over the rest of its body .
Apple ( edit ) Macintosh portable ( edit ) The Macintosh Portable , Apple 's first attempt at a battery - powered computer The first Apple Computer machine
designed to be used on the go was the 1989 Macintosh Portable ( although an LCD screen had been an option for the transportable Apple IIc in 1984 ) . Unlike the
Compaq LTE laptop released earlier in the year the Macintosh Portable was actually a `` luggable '' not a laptop , but the Mac Portable was praised for its
clear active matrix display and long battery life , but was a poor seller due to its bulk .
</item 7>

<item 8>
History of laptops
However , the Magnum had no nonvolatile memory , but could suspend and retain memory in RAM , including a RAM Disk ( D :) . A separate expansion box provided
dual 5.25 - inch floppy or 10 MB hard disk storage . Dulmont was eventually taken over by Time Office Computers , who marketed the Magnum internationally in 16
and 25 line LCD versions , and also introduced the brandname Kookaburra to emphasize its Australian origins . Ampere ( edit ) The Ampere , a laptop with a sleek
clamshell design by Ryu Oosake , was made in 1983 . It offered a MC68008 microprocessor dedicated to running an APL interpreter residing in ROM . It was
released as the Ampere WS - 1 . Tandy Model 100 ( edit ) The TRS - 80 Model 100 was an early portable computer introduced in 1983 . It was one of the first
notebook - style computers , featuring a keyboard and LCD , battery - powered , in a package roughly the size and shape of a notepad or a large book . It was
made by Kyocera , and originally sold in Japan as the Kyotronic 85 .
</item 8>

<item 9>
History of laptops
Another significant machine announced in 1981 , although first sold widely in 1983 , was the Epson HX - 20 . A simple handheld computer , it featured a full -
transit 68 - key keyboard , rechargeable nickel - cadmium batteries , a small ( 120 × 32 - pixel ) dot - matrix LCD with 4 lines of text , 20 characters per
line text mode , a 24 column dot matrix printer , a Microsoft BASIC interpreter , and 16 KB of RAM ( expandable to 32 KB ) . Through at least the late 1980s
Epson continued to release laptops such as the L3s . GRiD Compass ( edit ) Main article : Grid Compass The first laptop in the modern form was the Grid Compass
1101 , designed by Bill Moggridge in 1979 -- 80 , and released in 1983 . Enclosed in a magnesium case , it introduced the now familiar clamshell design , in
which the flat display folded shut against the keyboard . The computer could be run from batteries , and was equipped with a 320 × 200 - pixel
electroluminescent display and 384 kilobyte bubble memory .
</item 9>

<item 10>
History of laptops
IBM PC Convertible ( edit ) Also among the first commercial IBM - compatible laptops was the IBM PC Convertible , introduced in 1986 . It had a CGA - compatible
LCD and 2 floppy drives . It weighed 13 pounds ( 5.9 kg ) . Toshiba T1100 , T1000 , and T1200 ( edit ) Toshiba launched the Toshiba T1100 in 1985 , and has
subsequently described it as `` the world 's first mass - market laptop computer '' . It did not have a hard drive , and ran entirely from floppy disks . The
CPU was a 4.77 MHz Intel 80C88 , a variation of the popular Intel 8088 , and the display was a monochrome , text - only 640x200 LCD . It was followed in 1987 by
the T1000 and T1200 . Although limited floppy - based DOS machines , with the operating system stored in ROM , the Toshiba models were small and light enough to
be carried in a backpack , and could be run from lead - acid batteries .
</item 10>

<item 11>
History of laptops
The computer was not a clamshell , but provided a tiltable 8 line × 40 - character LCD screen above a full - travel keyboard . With its internal modem , it was
a highly portable communications terminal . Due to its portability , good battery life ( and ease of replacement ) , reliability ( it had no moving parts ) ,
and low price ( as little as US $300 ) , the model was highly regarded , becoming a favorite among journalists . It weighed less than 2 kg with dimensions of 30
× 21.5 × 4.5 centimeters ( 12 × 81⁄2 × 13⁄4 in ) . Initial specifications included 8 kilobytes of RAM ( expandable to 24 KB ) and a 3 MHz processor . The
machine was in fact about the size of a paper notebook , but the term had yet to come into use and it was generally described as a `` portable '' computer .
</item 11>

<item 12>
History of laptops
The Gateway Solo was the first notebook introduced with a Pentium processor and a CD - ROM . Also featuring a removable hard disk drive and floppy drive , the
Solo was the first three - spindle ( optical , floppy , and hard disk drive ) notebook computer , and was extremely successful within the consumer segment of
the market . In roughly the same time period the Dell Latitude , Toshiba Satellite , and IBM ThinkPad were reaching great success with Pentium - based two -
spindle ( hard disk and floppy disk drive ) systems directed toward the corporate market . Improved technology ( edit ) A 1997 Micron laptop Early laptop
displays were so primitive that PC Magazine in 1986 published an article discussing them with the headline `` Is It On Yet ? '' . It said of the accompanying
montage of nine portable computers , `` Pictured at the right are two screens and seven elongated smudges '' . The article stated that `` LCD screens still look
to many observers like Etch - a-Sketch toys , or gray chalk on a dirty blackboard '' , and predicted that until displays improved , `` laptops will continue to
be a niche rather than a mainstream direction '' .
</item 12>

<item 13>
History of laptops
It was equipped with a central 64K byte Ram , a keyboard with 58 alpha numeric keys and 11 numeric keys ( separate blocks ) , a 32 - character screen , a floppy
disk : capacity = 140 000 characters , of a thermal printer : speed = 28 characters / second , an asynchronous channel , a synchronous channel , a 220V power
supply . Designed for an operating temperature of 15 ° C to 35 ° C , it weighed 12 kg and its dimensions were 45cm x 45cm x 15cm . It provided total mobility .
Its operating system was Prologue . Osborne 1 ( edit ) An opened Osborne 1 computer , ready for use . The keyboard sits on the inside of the lid . The Osborne 1
is considered the first true mobile computer by most historians . Adam Osborne founded Osborne Computer and formed the Osborne 1 in 1981 . The Osborne 1 had a
five - inch screen , incorporating a modem port , two 5 1 / 4 floppy drives , a big collection of bundled software applications , and a battery pack . The
computer company was a failure and did not last for very long .
</item 13>

<item 14>
History of laptops
Commodore SX - 64 ( edit ) The Commodore SX - 64 , also known as the Executive 64 , or VIC - 64 in Europe , was a portable , briefcase or suitcase - size ``
luggable '' version of the popular Commodore 64 home computer , and was the first full - color portable computer . The SX - 64 featured a built - in five - inch
composite monitor and a built - in 1541 floppy drive . It weighed 20 pounds . The machine was carried by its sturdy handle , which doubled as an adjustable
stand . It was announced in January 1983 and released a year later , at $995 USD . Kaypro 2000 ( edit ) Possibly the first commercial IBM - compatible laptop
was the Kaypro 2000 , introduced in 1985 . With its brushed aluminum clamshell case , it was remarkably similar in design to modern laptops . It featured a 25
line by 80 character LCD , a detachable keyboard , and a pop - up 90 mm ( 3.5 - inch ) floppy drive .
</item 14>

<item 15>
History of laptops
Later models featured an Intel 80286 processor and a 20 MB hard disk drive . On the strength of this deal , ZDS became the world 's largest laptop supplier in
1987 and 1988 . ZDS partnered with Tottori Sanyo in the design and manufacturing of these laptops . This relationship is notable because it was the first deal
between a major brand and an Asian original equipment manufacturer . Hewlett - packard Vectra portable CS ( edit ) In 1987 , HP released a portable version of
their Vectra CS computer . It had the classic laptop configuration ( keyboard and monitor closes up clam - shell style in order to carry ) , however , it was
very heavy and fairly large . It had a full - size keyboard ( with separate numeric keypad ) and a large amber LCD screen . While it was offered with dual 3.5 -
inch floppy disk drives , the most common configuration was a 20 MB hard drive and a single floppy drive . It was one of the first machines with a 1.44 MB
density 3.5 - inch disk drive .
</item 15>

<item 16>
History of laptops
It was manufactured by Tadpole Technology ( now Tadpole Computer ) , who also manufactured laptops based on SPARC and Alpha microprocessors , the SPARCbook and
ALPHAbook lines , respectively . Windows 95 operating system ( edit ) The summer of 1995 was a significant turning point in the history of notebook computing .
In August of that year Microsoft introduced Windows 95 . It was the first time that Microsoft had implemented the advanced power management specification with
control in the operating system . Prior to this point each brand used custom BIOS , drivers and in some cases , ASICs , to optimize the battery life of its
machines . This move by Microsoft was controversial in the eyes of notebook designers because it greatly reduced their ability to innovate ; however , it did
serve its role in simplifying and stabilizing certain aspects of notebook design . Intel Pentium processor ( edit ) Windows 95 also ushered in the importance of
the CD - ROM drive in mobile computing , and initiated the shift to the Intel Pentium processor as the base platform for notebooks . The Gateway Solo was the
first notebook introduced with a Pentium processor and a CD - ROM .
</item 16>

<item 17>
History of laptops
The computer company was a failure and did not last for very long . Although it was large and heavy compared to today 's laptops , with a tiny 5 '' CRT monitor
, it had a near - revolutionary impact on business , as professionals were able to take their computer and data with them for the first time . This and other ``
luggables '' were inspired by what was probably the first portable computer , the Xerox NoteTaker . The Osborne was about the size of a portable sewing machine
, and could be carried on commercial aircraft . The Osborne 1 weighed close to 11 kg and was priced at $1795 . Bondwell 2 ( edit ) Although it was n't released
until 1985 , well after the decline of CP / M as a major operating system , the Bondwell 2 is one of only a handful of CP / M laptops . It used a Z - 80 CPU
running at 4 MHz , had 64 KBs of RAM , and a 3.5 '' floppy disk drive built in , which was unusual for CP / M laptops . The flip - up LCD display 's resolution
was 640x200 pixels .
</item 17>

<item 18>
History of laptops
Before laptop / notebook computers were technically feasible , similar ideas had been proposed , most notably Alan Kay 's Dynabook concept , developed at Xerox
PARC in the early 1970 s . One of the first reasonably portable computers was the Xerox NoteTaker , again developed at Xerox PARC , in 1976 . However , only 10
prototypes were built . Contents ( hide ) 1 Portal R2E CCMC 2 Osborne 1 3 Bondwell 2 4 Compaq Portable 5 Epson HX - 20 6 Grid Compass 7 Dulmont Magnum /
Kookaburra 8 Ampere 9 Tandy Model 100 10 Sharp and Gavilan 11 Kyotronic 85 12 Commodore SX - 64 13 Kaypro 2000 14 IBM PC Convertible 15 Toshiba T1100 , T1000 ,
and T1200 16 US Air Force 17 Hewlett - Packard Vectra Portable CS 18 Cambridge Z88 19 Compaq SLT / 286 20 NEC UltraLite 21 Apple 21.1 Macintosh Portable 21.
</item 18>

<item 19>
History of laptops
Cambridge Z88 ( edit ) Another notable computer was the Cambridge Z88 , designed by Clive Sinclair , introduced in 1988 . About the size of an A4 sheet of paper
as well , it ran on standard batteries , and contained basic spreadsheet , word processing , and communications programs . It anticipated the future
miniaturization of the portable computer , and as a ROM - based machine with a small display , can -- like the TRS - 80 Model 100 -- also be seen as a
forerunner of the personal digital assistant . Compaq SLT / 286 ( edit ) By the end of the 1980s , laptop computers were becoming popular among business people
. The COMPAQ SLT / 286 debuted in October 1988 , being the first battery - powered laptop to support an internal hard disk drive and a VGA compatible LCD screen
. It weighed 14 lbs . NEC Ultralite ( edit ) Main article : NEC UltraLite The NEC UltraLite , released in mid-1989 , was perhaps the first `` notebook ''
computer , weighing just 2 kg ( 4.4 lbs ) .
</item 19>

<item 20>
History of laptops
The flip - up LCD display 's resolution was 640x200 pixels . Bondwell 2 also included MicroPro 's complete line of CP / M software , including WordStar . The
Bondwell 2 was capable of displaying bitmapped graphics . The price of the Bondwell 2 was listed at $995 . Compaq portable ( edit ) The Compaq Portable was the
first portable computer created in 1982 which one of the first 100 % IBM PC compatible systems . The first shipment was in March 1983 and was priced at $2,995 .
The Compaq Portable folded up into a luggable case the size of a portable sewing machine . The third model of this development , Compaq Portable II , featured
high resolution graphics on its tube display . It was the first portable computer ready to be used on the shop floor , and for CAD and diagram display . It
established Compaq as a major brand on the market . Epson HX - 20 ( edit ) Epson HX - 20 ( 1981 ) Epson L3s ( ~ 1990 ? )
</item 20>
=== END ITEM id=ca4d81b56bf073dd ===

=== ITEM id=dd3e0023f3a7790d ===
Gold sentences and facts:
Sentence 0: "What the Water Gave Me" is a song by English indie rock band Florence and the Machine from their second studio album "Ceremonials" (2011).
  Fact 0.0: What the Water Gave Me is a song
  Fact 0.1: What the Water Gave Me is by English indie rock band Florence and the Machine
  Fact 0.2: What the Water Gave Me is from the band's second studio album Ceremonials
  Fact 0.3: The album Ceremonials is dated 2011
Sentence 1:  The song was written by lead singer Florence Welch and Francis "Eg" White, and produced by Paul Epworth.
  Fact 1.0: Lead singer Florence Welch wrote the song What the Water Gave Me
  Fact 1.1: Francis Eg White wrote the song What the Water Gave Me
  Fact 1.2: Paul Epworth produced the song What the Water Gave Me
Sentence 2: What the Water Gave Me ("Lo que el agua me dio" in Spanish) is an oil painting by Frida Kahlo that was completed in 1938.
  Fact 2.0: What the Water Gave Me is an oil painting by Frida Kahlo
  Fact 2.1: The painting is titled Lo que el agua me dio in Spanish
  Fact 2.2: Frida Kahlo completed the painting in 1938

Retrieved items:
<item 1>
Lover to Lover
"Lover to Lover" is a song by English indie rock band Florence and the Machine.

 The song was released on 30 November 2012, as a digital download on iTunes as the fifth and final single from their second studio album "Ceremonials" (2011).

 The song was written by Florence Welch and Francis "Eg" White and produced by Paul Epworth.

 The Ceremonials Tour version of "Lover to Lover" is an edited version of the original with further production by Chris Hayden.

 The song became the band's first single to miss the top 200 in the UK Singles Chart.
</item 1>

<item 2>
What the Water Gave Me (song)
"What the Water Gave Me" is a song by English indie rock band Florence and the Machine from their second studio album "Ceremonials" (2011).

 The song was written by lead singer Florence Welch and Francis "Eg" White, and produced by Paul Epworth.

 It was released on 23 August 2011 as the first promotional single from "Ceremonials".

 After the band performed the song in Berkeley, California on 12 June 2011, the studio version premiered on Florence and the Machine's official website.

 Welch decided to name the song "What the Water Gave Me" after seeing a Frida Kahlo painting of the same name.

 During an interview, she confirmed that the song was inspired by English writer Virginia Woolf.
</item 2>

<item 3>
Lungs (album)
Lungs is the debut studio album by English indie rock band Florence and the Machine, released on 3 July 2009 on Island Records.

 Frontwoman Florence Welch experimented with and honed the album's sound with bandmate Isabella Summers, while also collaborating with five record producers
including James Ford, Paul Epworth, Steve Mackey.

 The music on "Lungs" established Florence and the Machine as an internationally successful rock act, and also featured the group's successful mix of string
arrangements centered around Welch's vocal prowess.
</item 3>

<item 4>
Ceremonials Tour
The Ceremonials Tour was the second concert tour by English indie rock band Florence and the Machine.

 The tour included performances at Music festivals because it is lead singer Florence Welch's favourite way to perform live.

 Welch had originally planned to spend over one year touring for "Ceremonials" (their previous tour lasted almost three and a half years) before announcing that
the December 2012 dates would be the final performances of the tour.

 On 25 February 2013 it was announced that Florence and the Machine would be playing at the Coke Live Music Festival in Poland on 10 August 2013, and on 26
March 2013 it was announced that the band would be playing at Chime for Change's "The Sound of Change Live" concert at London's Twickenham Stadium alongside
Beyoncé, Ellie Goulding and Haim, amongst others.
</item 4>

<item 5>
The Ride (Catfish and the Bottlemen album)
The Ride is the second studio album by British indie rock band Catfish and the Bottlemen.

 It was released on 27 May 2016 through Capitol Records.
</item 5>

<item 6>
Elephant (album)
Elephant is the fourth album by the American alternative rock duo The White Stripes.

 Released on April 1, 2003 on V2 Records, its release garnered near unanimous critical acclaim and commercial success, garnering a nomination for Album of the
Year and a win for Best Alternative Music Album at the 46th Grammy Awards in 2004, peaking at No. 6 in the US "Billboard" charts and topping the UK album
charts.
</item 6>

<item 7>
Florence Welch (born 1986) leads English indie-rock band Florence + the Machine, formed in 2007 and acclaimed for dramatic production and powerful vocals. Their
debut, *Lungs* (2009), established international success; *Ceremonials* (2011) produced singles including “Shake It Out,” “What the Water Gave Me,” “Spectrum,”
“Never Let Me Go,” “No Light, No Light,” and “Lover to Lover.” Welch
</item 7>

<item 8>
BT’s Grammy-nominated *These Hopeful Machines* (2010) was a two-disc electronic album with guest vocalists; it spawned shortened and remix editions.
AlunaGeorge’s *I Remember* (2016) featured several collaborators, and its Popcaan-assisted single “I’m in Control” reached UK No. 39. Berlin’s *Pleasure Victim*
(1982/83), marking Terri Nunn’s return, became their best-selling, platinum-certified
</item 8>

<item 9>
These Hopeful Machines
These Hopeful Machines is the Grammy-nominated sixth studio album by American electronic musician BT.

 Released on February 1, 2010, the album sees collaborations with the likes of JES, Rob Dickinson, Christian Burns and Kirsty Hawkshaw, also featuring a cover
of "The Ghost in You" by The Psychedelic Furs.

 Because some tracks exceed 10 minutes in length, the album spans two discs with six tracks on each.

 In an effort to make the album more accessible to casual listeners, the record was eventually re-issued as a single-disc version with shorter tracks, titled
"These Humble Machines".

 In addition, the album would later spawn a double disc remix edition titled "These Re-Imagined Machines", also featured as a "Limited Collector’s Edition Box
Set".

 With great reception from the critics, the album was nominated for the 2011 Grammy Awards under Best Electronic/Dance Album.
</item 9>

<item 10>
Florence Welch
Florence Leontine Mary Welch (born 28 August 1986) is an English musician, singer and songwriter, best known as the vocalist of indie rock band Florence and the
Machine.
</item 10>

<item 11>
Spectrum (Say My Name)
"Spectrum" is a song by English indie rock band Florence and the Machine from their second studio album "Ceremonials" (2011).

 It was written by lead singer Florence Welch and Paul Epworth with production being handled by Epworth.

 The band premiered the song during a concert at Brooklyn's Creators Project on 15 October 2011, prior to the release of the album.

 The album version of "Spectrum" is a downtempo orchestral pop, R&B, krautrock and disco song.

 The accompanying music video for the song premiered on 30 May 2012.

 It was directed by David LaChapelle and John Byrne.
</item 11>

<item 12>
No Light, No Light
No Light, No Light is a song by English indie rock band Florence and the Machine from their second studio album, "Ceremonials" (2011).

 The song was written by band members Florence Welch and Isabella Summers while the production was handled by Paul Epworth.

 Island Records released the song as the second single from the album on 16 January 2012.

 The song was the first one written for the album in the band's tour bus in Amsterdam.

 Lyrically, in the song, Welch is expressing frustration about the state of her fragile relationship and she further tries to keep it together.

 "No Light, No Light" received positive reviews by music critics who generally praised Welch's vocals and the drum-led instrumentation.

 It was also placed on several critics' year-end lists of best singles.

 The song peaked at number fifty on the UK Singles Chart, the Irish Singles Chart and number thirty nine on the US "Billboard" Alternative Songs chart.
</item 12>

<item 13>
1979 (song)
"1979" is a song by American alternative rock band the Smashing Pumpkins.

 Released in 1996 as the second single from their third studio album, "Mellon Collie and the Infinite Sadness", "1979" was written by frontman Billy Corgan, and
features loops and samples that were uncharacteristic of previous Smashing Pumpkins songs.

 The song was written as a coming of age story by Corgan.

 In the year 1979, Corgan was 12 and this is what he considered his transition into adolescence.

 The song was popular with critics and fans; Allmusic's Amy Hanson called it a "somewhat surprising hit".

 The song was nominated for the Record of the Year and Best Rock Performance by a Duo or Group with Vocal at the 39th Annual Grammy Awards, and won an MTV Video
Music Award for Best Alternative Video.

 In 2012, it was voted the second-best Smashing Pumpkins song by Rolling Stone magazine readers.
</item 13>

<item 14>
What the Water Gave Me (painting)
What the Water Gave Me ("Lo que el agua me dio" in Spanish) is an oil painting by Frida Kahlo that was completed in 1938.

 It is sometimes referred to as "What I Saw in the Water".
</item 14>

<item 15>
Florence and the Machine
Florence and the Machine (stylised as Florence + the Machine) are an English indie rock band that formed in London in 2007, consisting of lead singer Florence
Welch, keyboardist Isabella Summers, and a collaboration of other artists.

 The band's music received praise across the media, especially from the BBC, which played a large part in their rise to prominence by promoting Florence and the
Machine as part of "BBC Introducing".

 At the 2009 Brit Awards they received the Brit Awards "Critics' Choice" award.

 The band's music is renowned for its dramatic and eccentric production and also Welch's powerful vocal performances.
</item 15>

<item 16>
Sweet Nothing
"Sweet Nothing" is a song by Scottish recording artist and record producer Calvin Harris from his third studio album, "18 Months" (2012).

 It features vocals from Florence and the Machine singer Florence Welch.

 Harris previously worked with the band in a remix of their single, "Spectrum" (2012).

 While recording "18 Months", Harris expressed interest in working with Welch.

 He mentioned that it was not easy and he had to chase her, due to schedule conflicts.

 Welch accepted his invitation and the two recorded "Sweet Nothing".

 The track premiered on "The Chris Moyles Show" on BBC Radio 1 on 28 August 2012 and was later released as the fifth single from the album on 12 October 2012.
</item 16>

<item 17>
The collection surveys music albums, artists, songs, and genres across rock, pop, metal, and electronic music. Highlights include Patty Griffin’s 2004 album
*Impossible Dream*; Edward Sharpe and the Magnetic Zeros’ 2013 album and 2010 single; the White Stripes’ rise, breakup, acclaimed *Elephant* (2003), and
Grammy-winning “Seven Nation Army”; and biographies of Meg White and Jack White. Other entries cover releases by Steve Winwood
</item 17>

<item 18>
Shake It Out
"Shake It Out" is a song by English indie rock band Florence and the Machine, released as the first official single from their second studio album,
"Ceremonials" (2011).

 It was written by Florence Welch and Paul Epworth, while production was handled by Epworth.

 The song was digitally released in Australia on 14 September 2011, and it was available in the United States on 19 October.

 It had its radio debut on XFM on 14 September 2011 in the United Kingdom.

 Welch revealed that the song was written within an hour and according to her it talked about shaking the regrets and the things that were haunting her.
</item 18>

<item 19>
Wish That You Were Here
"Wish That You Were Here" is a song by the English indie rock band Florence and the Machine, written by Florence Welch, Andrew Wyatt, and Emilie Haynie, and was
released on Island Records on 26 August 2016.

 The song was made available via digital download, and is featured on the soundtrack of the film "Miss Peregrine's Home for Peculiar Children" which was
directed by Tim Burton.

 Welch — a long-time fan of Burton's work — had expressed interest in collaborating with him long before the recording of "Wish That You Were Here" as they
shared similar artistic themes.

 Upon release, the composition was positively received by music critics and reached number 128 on the UK Singles Chart.
</item 19>

<item 20>
Never Let Me Go (Florence and the Machine song)
"Never Let Me Go" is a song by English indie rock band Florence and the Machine from their second studio album, "Ceremonials" (2011).

 The song was written by Florence Welch and Paul Epworth while production was handled by Epworth.

 Island Records released the song as the third single from the album on 30 March 2012.

 The band first premiered the song during one of their concerts before the release of the album on 15 October 2011.

 A Clams Casino remix of the song was placed on the 12" white vinyl single which was available for pre-order on 22 March 2012.
</item 20>
=== END ITEM id=dd3e0023f3a7790d ===

=== ITEM id=dbce603a96a4a925 ===
Gold sentences and facts:
Sentence 0: Superfecundation is the fertilization of two or more ova from the same cycle by sperm from separate acts of sexual intercourse , which can lead to twin babies from two separate biological fathers . The term superfecundation is derived from fecund , meaning the ability to produce offspring . Heteropaternal superfecundation refers to the fertilization of two separate ova by two different fathers . Homopaternal superfecundation refers to the fertilization of two separate ova from the same father , leading to fraternal twins . While heteropaternal superfecundation is referred to as a form of atypical twinning , genetically , the twins are half siblings . Superfecundation , while rare , can occur through either separate occurrences of sexual intercourse or through artificial insemination .
  Fact 0.0: Superfecundation is the fertilization of two or more ova from the same cycle by sperm from separate acts of sexual intercourse.
  Fact 0.1: Superfecundation can lead to twin babies from two separate biological fathers.
  Fact 0.2: The term superfecundation is derived from fecund.
  Fact 0.3: Fecund means the ability to produce offspring.
  Fact 0.4: Heteropaternal superfecundation refers to the fertilization of two separate ova by two different fathers.
  Fact 0.5: Homopaternal superfecundation refers to the fertilization of two separate ova from the same father.
  Fact 0.6: Homopaternal superfecundation leads to fraternal twins.
  Fact 0.7: Heteropaternal superfecundation is referred to as a form of atypical twinning.
  Fact 0.8: Genetically, the twins from heteropaternal superfecundation are half siblings.
  Fact 0.9: Superfecundation is rare.
  Fact 0.10: Superfecundation can occur through separate occurrences of sexual intercourse.
  Fact 0.11: Superfecundation can occur through artificial insemination.

Retrieved items:
<item 1>
Superfecundation
PMID 8064269 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Superfecundation&oldid=818981440 '' Categories : Reproduction Twin Triplets Multiple
births Free sex Sibling Hidden categories : Articles needing more detailed references All articles with dead external links Articles with dead external links
from June 2017 Articles needing additional references from May 2009 All articles needing additional references Talk Contents About Wikipedia Deutsch فارسی
Français Nederlands Polski Português Русский Slovenčina Edit links This page was last edited on 6 January 2018 , at 18 : 28 . About Wikipedia
</item 1>

<item 2>
Mitosis produces two genetically identical daughter cells, each carrying one copy of each replicated chromatid. Prenatal age may be measured from fertilization
(“fertilization” or embryonic age) or from the last menstrual period (gestational age), conventionally differing by 14 days. Actual ovulation timing varies
widely: typically about 14.6 days after menstruation, with broad prediction intervals. Birth averages 268 days after ovulation (SD 10 days). Fertilization age
can
</item 2>

<item 3>
Superfecundation
Fertility and Sterility. 76 ( 3 ) : 621 -- 3 . doi : 10.1016 / S0015 - 0282 ( 01 ) 01976 - 8 . PMID 11532493 . Jump up ^ Susan Scutti ( November 3 , 2017 ) . ``
Surrogate mom delivers two babies , one her own '' . CNN . Further reading ( edit ) `` Doctors Discover Dallas Twins Have Two Different Dads '' , Fox News , Sky
News , 2009 Lu , H.L. ; Wang , C.X. ; Wu , F.Q. ; Li , J.J. ( 1994 ) . `` Paternity identification in twins with different fathers '' . Journal of forensic
sciences . 39 ( 4 ) : 1100 -- 2 . PMID 8064269 .
</item 3>

<item 4>
Human fertilization
This possibility has been investigated by computer simulations of the fertilization process . See also ( edit ) Spontaneous conception , the unassisted
conception of a subsequent child after prior use of assisted reproductive technology References ( edit ) Jump up ^ Garrison , Fielding . An Introduction to the
History of Medicine , pages 566 - 567 ( Saunders 1921 ) . Jump up ^ `` Archived copy '' . Archived from the original on 2011 - 12 - 22 . Retrieved 2016 - 01 -
24 . Jump up ^ http://www.americanpregnancy.org/preventingpregnancy/pregnancyfaqmyths.html Jump up ^ Lawyers Guide to Forensic Medicine SBN 978 - 1 - 85941 -
159 - 9 By Bernard Knight - Page 188 `` Pregnancy is well known to occur from such external ejaculation ... '' Jump up ^ `` Fertilization of the Ovum '' . Gray
's Anatomy . Retrieved 2010 - 10 - 16 . Jump up ^ `` Fertilization '' . Retrieved 28 July 2010 .
</item 4>

<item 5>
Human fertilization
As a population , sperm cells have on average 50 % genome similarity so the premature acrosomal reactions aid fertilization by a member of the same cohort . It
may be regarded as a mechanism of kin selection . Recent studies have shown that the egg is not passive during this process . Cortical reaction ( edit ) Once
the sperm cells find their way past the zona pellucida , the cortical reaction occurs . Cortical granules inside the secondary oocyte fuse with the plasma
membrane of the cell , causing enzymes inside these granules to be expelled by exocytosis to the zona pellucida . This in turn causes the glyco - proteins in
the zona pellucida to cross-link with each other -- i.e. the enzymes cause the ZP2 to hydrolyse into ZP2f -- making the whole matrix hard and impermeable to
sperm . This prevents fertilization of an egg by more than one sperm . The cortical reaction and acrosome reaction are both essential to ensure that only one
sperm will fertilize an egg . Fusion ( edit ) Fertilization and implantation in humans .
</item 5>

<item 6>
Superfecundation
PMID 1488855 . Jump up ^ Fierro , Pamela Prindle ( January 5 , 2016 ) , `` Heteropaternal Superfecundation - Twins with Different Fathers '' , About.com ,
archived from the original on April 4 , 2016 Jump up ^
https://www.scopus.com/record/display.uri?eid=2-s2.0-0020008620&origin=inward&txGid=F6227767DB3CDB724EA92EFC60A5A985.wsnAw8kcdt7IPYLO0V48gA%3a2 Jump up ^
Amsalem , Hagai ; Tsvieli , Rimona ; Zentner , Bat Sheva ; Yagel , Simcha ; Mitrani - Rosenbaum , Stella ; Hurwitz , Arye ( 2001 ) . `` Monopaternal
superfecundation of quintuplets after transfer of two embryos in an in vitro fertilization cycle '' . Fertility and Sterility. 76 ( 3 ) : 621 -- 3 .
</item 6>

<item 7>
Superfecundation
This led to the discovery that the twins had different fathers . In 1982 , twins who were born with two different skin colors were discovered to be conceived as
a result of heteropaternal superfecundation . In 2001 , a case of spontaneous monopaternal superfecundation was reported after a woman undergoing IVF treatments
gave birth to quintuplets after only two embryos were implanted . Genetic testing supported that the twinning was not a result of the embryos splitting , and
that all five boys shared the same father . In 2016 , an IVF - implanted surrogate mother gave birth to two children : one genetically unrelated child from an
implanted embryo , and a biological child from her own egg and her husband 's sperm . See also ( edit ) Castor and Pollux , said to be twins having different
fathers Chimera ( genetics ) Mixed twins Polyspermy References ( edit ) Jump up ^ Worland , Justin ( May 8 , 2015 ) . `` The Science of How Women Can Have Twins
With 2 Different Fathers '' . Time . Retrieved March 23 , 2017 .
</item 7>

<item 8>
Superfecundation occurs when two or more eggs released in one menstrual cycle are fertilized by sperm from separate acts of intercourse or artificial
insemination. If the sperm come from different fathers, the fraternal twins are genetic half-siblings; if from the same father, they are ordinary fraternal
twins. Eggs remain fertilizable for 12–48 hours, while sperm can survive up to five days. Heteropaternal superfecundation is common in some animals but rare in
humans;
</item 8>

<item 9>
Superfecundation occurs when separate eggs are fertilized in the same cycle. Heteropaternal superfecundation can produce twins with different fathers; a 1982
case involved twins with different skin colors. Monopaternal superfecundation—multiple fertilizations by the same father—was reported in 2001 when IVF resulted
in quintuplets after two embryos were transferred. In 2016, a surrogate gave birth to an implanted embryo’s child and a second child
</item 9>

<item 10>
Human fertilization
This is why all mitochondria in humans are of maternal origin . Still , a considerable amount of RNA from the sperm is delivered to the resulting embryo and
likely influences embryo development and the phenotype of the offspring . Replication ( edit ) The pronuclei migrate toward the center of the oocyte , rapidly
replicating their DNA as they do so to prepare the zygote for its first mitotic division . Mitosis ( edit ) Usually 23 chromosomes from spermatozoon and 23
chromosomes from egg cell fuse ( half of spermatozoons carry X chromosome and the other half Y chromosome ) . Their membranes dissolve , leaving no barriers
between the male and female chromosomes . During this dissolution , a mitotic spindle forms between them . The spindle captures the chromosomes before they
disperse in the egg cytoplasm . Upon subsequently undergoing mitosis ( which includes pulling of chromatids towards centrioles in anaphase ) the cell gathers
genetic material from the male and female together . Thus , the first mitosis of the union of sperm and oocyte is the actual fusion of their chromosomes .
</item 10>

<item 11>
Human fertilization
Each of the two daughter cells resulting from that mitosis has one replica of each chromatid that was replicated in the previous stage . Thus , they are
genetically identical . Fertilization age ( edit ) Fertilization is the event most commonly used to mark the zero point in descriptions of prenatal development
of the embryo or fetus . The resultant age is known as fertilization age , fertilizational age , embryonic age , fetal age or ( intrauterine ) developmental (
IUD ) age . Gestational age , in contrast , takes the beginning of the last menstrual period ( LMP ) as the zero point . By convention , gestational age is
calculated by adding 14 days to fertilization age and vice versa . In fact , however , fertilization usually occurs within a day of ovulation , which , in turn
, occurs on average 14.6 days after the beginning of the preceding menstruation ( LMP ) . There is also considerable variability in this interval , with a 95 %
prediction interval of the ovulation of 9 to 20 days after menstruation even for an average woman who has a mean LMP - to - ovulation time of 14.6 .
</item 11>

<item 12>
Superfecundation
PMID 26548710 . Jump up ^ Wenk , R.E. ; Houtz , T ; Brooks , M ; Chiafari , F.A. ( 1992 ) . `` How frequent is heteropaternal superfecundation ? '' . Acta
geneticae medicae et gemellologiae. 41 ( 1 ) : 43 -- 7 . PMID 1488855 .
</item 12>

<item 13>
Gamete
Sex determination in humans and birds ( edit ) In humans , a normal ovum can carry only an X chromosome ( of the X and Y chromosomes ) , whereas a sperm may
carry either an X or a Y ( a non-normal ovum can end up carrying two or no X chromosomes , as a result of a irregularity at either of the two stages of meiosis
, while a non-normal sperm cell can end up carrying either no sex - defining chromosomes , an XY pair , or XX pair as a result of the forementioned reason ) ;
ergo the male sperm can play a role in determining the sex of any resulting zygote , if the zygote has two X chromosomes it may develop into a female , if it
has an X and a Y chromosome , it may develop into a male . For birds , the female ovum determines the sex of the offspring , through the ZW sex - determination
system . Artificial gametes ( edit ) Artificial gametes , also known as In vitro derived gametes ( IVD ) , stem cell - derived gametes ( SCDGs ) , and In vitro
generated gametes ( IVG ) , are gametes derived from stem cells .
</item 13>

<item 14>
Human fertilization
Jump up ^ `` Fertilization '' . Retrieved 28 July 2010 . Jump up ^ Angier , Natalie ( 2007 - 06 - 12 ) . `` Sleek , Fast and Focused : The Cells That Make Dad
Dad '' . The New York Times . Jump up ^ Suzanne Wymelenberg , Science and Babies , National Academy Press , page 17 Jump up ^ Richard E. Jones and Kristin H.
Lopez , Human Reproductive Biology , Third Edition , Elsevier , 2006 , page 238 Jump up ^ `` Fertilization : The Cortical Reaction '' . Boundless . Boundless .
Retrieved 14 March 2013 . Jump up ^ Jodar , M. ; Selvaraju , S. ; Sendler , E. ; Diamond , M.P. ; Krawetz , S.A. ; for the Reproductive Medicine Networks ( 2013
) . `` The presence , role and clinical use of spermatozoal RNAs '' . Human Reproduction Update. 19 ( 6 ) : 604 -- 624 .
</item 14>

<item 15>
Superfecundation
This is known as superfetation . Heteropaternal superfecundation in mammals ( edit ) Heteropaternal superfecundation is common in animals such as cats and dogs
. Stray dogs can produce litters in which every puppy has a different sire . Though rare in humans , cases have been documented . In one study on humans , the
frequency was 2.4 % among dizygotic twins whose parents had been involved in paternity suits . Cases involving superfecundation ( edit ) Koen and Teun Stuart ,
Dutch boys who were the result of in vitro fertilization ( IVF ) . In a mixup at the laboratory , equipment had been used twice , causing another man 's sperm
to be mixed with the intended father 's . In 1995 , a young woman gave birth to diamniotic monochorionic twins , who were originally assumed to be monozygotic
twins until a paternity suit led to a DNA test . This led to the discovery that the twins had different fathers .
</item 15>

<item 16>
Human fertilization usually follows ejaculation and ovulation, though assisted or other sequences are possible. Sperm enzymes penetrate the egg’s corona radiata
and outer coat; sperm and egg membranes then fuse. The sperm head enters, while the egg forms a perivitelline membrane that blocks additional sperm. Fusion of
the sperm and egg nuclei creates a diploid zygote. In IVF, fertilization occurs outside the womb.
</item 16>

<item 17>
Superfecundation
Contents ( hide ) 1 Conception 2 Heteropaternal superfecundation in mammals 3 Cases involving superfecundation 4 See also 5 References 6 Further reading
Conception ( edit ) Superfecundation most commonly happens within hours or days of the first instance of fertilization with ova released during the same cycle .
The time window when eggs are able to be fertilized is small . Sperm cells can live inside a female 's body for four to five days . Once ovulation occurs , the
egg remains viable for 12 -- 48 hours before it begins to disintegrate . Thus , the fertile period can span five to seven days . Ovulation is usually suspended
during pregnancy to prevent further ova becoming fertilized and to help increase the chances of a full - term pregnancy . However , if an ovum is released after
the female was already impregnated when previously ovulating , a chance of a second pregnancy occurs , albeit at a different stage of development . This is
known as superfetation .
</item 17>

<item 18>
Human fertilization
In a reference group representing all women , the 95 % prediction interval of the LMP - to - ovulation is 8.2 to 20.5 days . The average time to birth has been
estimated to be 268 days ( 38 weeks and two days ) from ovulation , with a standard deviation of 10 days or coefficient of variation of 3.7 % . Fertilization
age is sometimes used postnatally ( after birth ) as well to estimate various risk factors . For example , it is a better predictor than postnatal age for risk
of intraventricular hemorrhage in premature babies treated with extracorporeal membrane oxygenation . Diseases ( edit ) Various disorders can arise from defects
in the fertilization process . Polyspermy results from multiple sperm fertilizing an egg . However , some researchers have found that in rare pairs of fraternal
twins , their origin might have been from the fertilization of one egg cell from the mother and eight sperm cells from the father . This possibility has been
investigated by computer simulations of the fertilization process .
</item 18>

<item 19>
Superfecundation
Time . Retrieved March 23 , 2017 . Jump up ^ `` Public Education Pamphlets '' . sogc.org . ^ Jump up to : Ambach , E ; Parson , W ; Brezinka , C ( 2000 ) . ``
Superfecundation and dual paternity in a twin pregnancy ending with placental abruption '' . Journal of forensic sciences . 45 ( 1 ) : 181 -- 3 . PMID 10641935
. ^ Jump up to : McNamara , Helen C. ; Kane , Stefan C. ; Craig , Jeffrey M. ; Short , Roger V. ; Umstad , Mark P. ( 2016 ) . `` A review of the mechanisms and
evidence for typical and atypical twinning '' . American Journal of Obstetrics and Gynecology. 214 ( 2 ) : 172 -- 91 . doi : 10.1016 / j. ajog. 2015.10. 930 .
PMID 26548710 . Jump up ^ Wenk , R.E.
</item 19>

<item 20>
Superfecundation
Superfecundation - wikipedia Superfecundation Jump to : navigation , search This article needs additional citations for verification . Please help improve this
article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2009 ) ( Learn how and when to remove this template
message ) Superfecundation is the fertilization of two or more ova from the same cycle by sperm from separate acts of sexual intercourse , which can lead to
twin babies from two separate biological fathers . The term superfecundation is derived from fecund , meaning the ability to produce offspring . Heteropaternal
superfecundation refers to the fertilization of two separate ova by two different fathers . Homopaternal superfecundation refers to the fertilization of two
separate ova from the same father , leading to fraternal twins . While heteropaternal superfecundation is referred to as a form of atypical twinning ,
genetically , the twins are half siblings . Superfecundation , while rare , can occur through either separate occurrences of sexual intercourse or through
artificial insemination .
</item 20>
=== END ITEM id=dbce603a96a4a925 ===
