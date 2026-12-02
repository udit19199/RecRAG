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

=== ITEM id=fea9f790fdaef0dc ===
Gold sentences and facts:
Sentence 0: In 1908 , the first five - day workweek in the United States was instituted by a New England cotton mill so that Jewish workers would not have to work on the Sabbath from sundown Friday to sundown Saturday . In 1926 , Henry Ford began shutting down his automotive factories for all of Saturday and Sunday . In 1929 , the Amalgamated Clothing Workers of America Union was the first union to demand a five - day workweek and receive it . After that , the rest of the United States slowly followed , but it was not until 1940 , when a provision of the 1938 Fair Labor Standards Act mandating a maximum 40 - hour workweek went into effect , that the two - day weekend was adopted nationwide .
  Fact 0.0: In 1908, the first five-day workweek in the United States was instituted by a New England cotton mill.
  Fact 0.1: The New England cotton mill instituted the five-day workweek so that Jewish workers would not have to work on the Sabbath from sundown Friday to sundown Saturday.
  Fact 0.2: In 1926, Henry Ford began shutting down his automotive factories for all of Saturday and Sunday.
  Fact 0.3: In 1929, the Amalgamated Clothing Workers of America Union was the first union to demand a five-day workweek.
  Fact 0.4: In 1929, the Amalgamated Clothing Workers of America Union received a five-day workweek.
  Fact 0.5: After that, the rest of the United States slowly followed.
  Fact 0.6: The two-day weekend was not adopted nationwide until 1940.
  Fact 0.7: The two-day weekend was adopted nationwide in 1940, when a provision of the 1938 Fair Labor Standards Act mandating a maximum 40-hour workweek went into effect.

Retrieved items:
<item 1>
Workweek and weekend
Of the remaining 50 % , 23 % have taken steps to reform their 6 - day workweek through such measures as reducing the working week from 6 days to 5.5 days .
United states ( edit ) The standard working week in the United States begins on Monday and ends on Friday , 40 hours per week , with Saturday and Sunday being
weekend days . However , in practice , only 42 % of employees work 40 - hour weeks . The average workweek for full - time employees is 47 hours . Most stores
are open for business on Saturday and often on Sunday as well , except in a few places where prohibited by law ( see Blue law ) . Increasingly , employers are
offering compressed work schedules to employees . Some government and corporate employees now work a 9 / 80 work schedule ( 80 hours over 9 days during a two -
week period ) -- commonly 9 hour days Monday to Thursday , 8 hours on one Friday , and off the following Friday . Jobs in healthcare , law enforcement ,
transportation , retail , and other service positions commonly require employees to work on the weekend or to do shift work .
</item 1>

<item 2>
Workweek and weekend
In some Christian traditions , Sunday is the `` day of rest and worship '' . Jewish Shabbat or Biblical Sabbath lasts from sunset on Friday to the fall of full
darkness on Saturday ; as a result , the weekend in Israel is observed on Friday -- Saturday . Some Muslim - majority countries historically had a Thursday --
Friday or Friday -- Saturday weekend ; however , recently many such countries have shifted from Thursday -- Friday to Friday -- Saturday , or to Saturday --
Sunday . The Christian Sabbath was just one day each week , but the preceding day ( the Jewish Sabbath ) came to be taken as a holiday as well in the twentieth
century . This shift has been accompanied by a reduction in the total number of hours worked per week , following changes in employer expectations . The present
- day concept of the ' week - end ' first arose in the industrial north of Britain in the early part of nineteenth century and was originally a voluntary
arrangement between factory owners and workers allowing Saturday afternoon off from 2pm in agreement that staff would be available for work sober and refreshed
on Monday morning . The Amalgamated Clothing Workers of America Union was the first to successfully demand a five - day work week in 1929 .
</item 2>

<item 3>
Workweek and weekend
In 1926 , Henry Ford standardized on a five - day workweek , instead of the prevalent six days , without reducing employees ' pay . Hours worked stabilized at
about 49 per week during the 1920s , and during the Great Depression fell below 40 . During the Depression , President Herbert Hoover called for a reduction in
work hours in lieu of layoffs . Later , President Franklin Roosevelt signed the Fair Labor Standards Act of 1938 , which established a five - day , 40 - hour
workweek for many workers . The proportion of people working very long weeks has since risen , and the full - time employment of women has increased
dramatically . The New Economics Foundation has recommended moving to a 21 - hour standard workweek to address problems with unemployment , high carbon
emissions , low well - being , entrenched inequalities , overworking , family care , and the general lack of free time . The Center for Economic and Policy
Research states that reducing the length of the work week would slow climate change and have other environmental benefits . Around the world ( edit ) (
Countries listed alphabetically . Some countries have Saturday a normal school day .
</item 3>

<item 4>
Workweek and weekend
See One fixed day off and one flexible rest day policy . Tanzania 40 Monday -- Friday 9 Togo 40 Monday -- Friday 8 Thailand 40 Monday -- Friday 8 Trinidad and
Tobago 40 Monday -- Friday 8 Tunisia 40 Monday -- Friday 8 Turkey 45 Monday -- Friday 9 Ukraine 40 Monday -- Friday 8 United Arab Emirates 40 - 45 ( 30 during
Ramadan ) Sunday -- Thursday ( since September 2006 ) 8 to 9 ( regular hours minus 2 hours during Ramadan for all employees ) United Kingdom 40 Monday -- Friday
8 United States 40 Monday -- Friday 8 Uganda 48 Monday -- Saturday 8 Vietnam 40 Monday -- Friday 8 Yemen 40 Sunday -- Thursday 8 Congo , Democratic Republic of
40 Monday -- Friday 8 Zambia 40 Monday -- Friday 8 Zimbabwe 40 Monday -- Friday 8 ; Most people work half a day on Saturday Australia ( edit ) In Australia the
working week begins on Monday and terminates on Friday . An eight - hour working day is the norm .
</item 4>

<item 5>
Most countries have two-day weekends, but days vary by religious tradition; proposals for shorter workweeks cite social and economic benefits. Schedules differ
widely: China adopted Monday–Friday work in 1995, though many factories work Saturdays and holiday dates may be swapped; some regions encourage Friday-afternoon
starts. Hong Kong and Japan shifted many workers toward five-day weeks, while retail often operates weekends. Other examples include India’s common six-day
week, Mexico’s 48-hour week, and Russia’s
</item 5>

<item 6>
Workweek and weekend
The Sydney Morning Herald . Retrieved 10 June 2017 . ^ Jump up to : Witold Rybczynski ( August 1991 ) . `` Waiting for the Weekend '' . The Atlantic . pp. 35 --
52 . Jump up ^ Sahadi , Jeanne ( 2007 - 06 - 07 ) . `` 22 % of workers work more than 48 hours a week , study finds -- Jun. 7 , 2007 '' . Money.cnn.com .
Retrieved 2016 - 09 - 10 . Jump up ^ Gapminder Foundation ( 2011 ) `` Gapminder World '' graph of working hours per week plotted against purchasing power - and
inflation - adjusted GDP per capita over time Archived November 27 , 2016 , at the Wayback Machine . gapminder.org ^ Jump up to : Hunnicutt , B.K. ( 1984 ) ``
The End of Shorter Hours '' Archived March 21 , 2015 , at the Wayback Machine . Labor History 25 : 373 -- 404 ^ Jump up to : Lombardo , C.N.
</item 6>

<item 7>
The workweek is time devoted to labour, contrasted with the weekend for rest. Monday–Friday work and Saturday–Sunday weekends predominate in the West, but
religious and regional customs vary: Israel generally rests Friday–Saturday, while Muslim-majority countries have shifted from Thursday/Friday or
Friday/Saturday toward Saturday/Sunday. The modern weekend emerged in 19th-century Britain; five-day weeks spread in the United States, becoming widespread
after the 1938 Fair Labor Standards Act established a
</item 7>

<item 8>
Workweek and weekend
The typical workweek is five days , Sunday to Thursday , with 8.6 hours a day as the standard , with anything beyond that considered overtime . A minority of
jobs operate on a partial six - day Sunday - Friday workweek , with 8 hours of work per day for the first five days and three hours on Friday as the standard
hours before overtime . A six - day workweek with Friday as a partial workday used to be the standard in Israel . Many Israelis work overtime hours , with a
maximum of 12 overtime hours a week permitted by law . Most offices and businesses run on a five - day week , though many stores , post offices , banks , and
schools are open and public transportation runs six days a week . Almost all businesses are closed during Saturday , and most public services except for
emergency services , including almost all public transport , are unavailable on Saturdays . However , some shops , restaurants , cafes , places of entertainment
, and factories are open on Saturdays , and a few bus and share taxi lines are active . Employees who work Saturdays , particularly service industry workers ,
public sector workers , and pilots , are compensated with alternative days off .
</item 8>

<item 9>
Workweek and weekend
Retail businesses mostly operate Monday through Saturday , with larger establishments being open seven days a week . China ( edit ) In China , there is a five -
day Monday - Friday working week , prior to which work on Saturday was standard . China began the two - day Saturday -- Sunday weekend on May 1 , 1995 . Most
government employees work 5 days a week ( including officials and industrial management ) . Most manufacturing facilities operate on Saturdays as well . However
, most shops , museums , cinemas and commercial establishments open on Saturdays , Sundays and holidays . Banks are also open throughout the weekend and on most
public holidays . During the period of public holidays , swapped holidays are common between the actual holiday and weekend , so a three - day or seven - day
holiday periods are created . The nearby Saturday or Sunday may be changed to a normal working day . For example , on a three - day holiday period , if the
actual holiday falls on a Tuesday , Monday will be swapped as a holiday , and citizens are required to work on the previous Saturday .
</item 9>

<item 10>
Workweek and weekend
In 2014 , the average workweek was 45.8 hours for men and 37.1 hours for women . Japan ( edit ) The standard business office working week in Japan begins on
Monday and ends on Friday , 40 hours per week . This system became common between 1980 and 2000 . Before then , most workers in Japan worked full - time from
Monday to Friday and a half day on Saturday , 45 -- 48 hours per week . Public schools and facilities ( excluding city offices ) are generally open on Saturdays
for half a day . Mexico ( edit ) Mexico has a 48 - hour work week ( 8 hours × 6 days ) , it is a custom in most industries and trades to work half day on
Saturday . Most public employees work Monday to Friday as well in some office companies . Shops and retailers open on Saturday and Sunday in most large cities .
Mongolia ( edit ) Mongolia has a Monday to Friday working week , with a normal maximum time of 40 hours . Most shops are also open on weekends , many large
retail chains having full opening hours even on Sunday .
</item 10>

<item 11>
Workweek and weekend
A series of workweek reforms in the mid-to - late 2000s and early 2010s brought much of the Arab World in synchronization with the majority of countries around
the world , in terms of working hours , the length of the workweek , and the days of the weekend . The International Labour Organization ( ILO ) currently
defines a workweek exceeding 48 hours as excessive . A 2007 study by the ILO found that at least 614.2 million people around the world were working excessive
hours . Length ( edit ) This day planner chart ( which can be used for any months ) shows the workweek days as white boxes and the weekend days as light blue -
coloured boxes . Actual workweek lengths have been falling in the developed world . Every reduction of the length of the workweek has been accompanied by an
increase in real per - capita income . In the United States , the workweek length reduced slowly from before the Civil War to the turn of the 20th century . A
rapid reduction took place from 1900 to 1920 , especially between 1913 and 1919 , when weekly hours fell by about eight percent .
</item 11>

<item 12>
Workweek and weekend
( February 4 , 2010 ) `` Shorter Workweek in a Tough Economy '' Archived November 28 , 2016 , at the Wayback Machine . Wisconsin Employment Law Letter (
hrhero.com ) Jump up ^ Rones et al. ( 1997 ) `` Trends in Hours of Work since the Mid-1970s '' Archived June 24 , 2016 , at the Wayback Machine . Monthly Labor
Review 120 ( 3 ) : 3 -- 12 Jump up ^ Coote , Anna ; Franklin , Jane ; Simms , Andrew ( February 2010 ) . `` 21 hours : Why a shorter working week can help us
all to flourish in the 21st century '' ( PDF ) . London : New Economics Foundation . ISBN 978 - 1 - 904882 - 70 - 1 . Archived from the original ( PDF ) on 9
February 2016 . Retrieved 18 October 2016 . Jump up ^ Stuart , H.
</item 12>

<item 13>
Workweek and weekend
A number of provinces and municipalities across China , including Hebei , Jiangxi and Chongqing , have issued new policies , calling on companies to create 2.5
- day weekends . Under the plan , government institutions , state - owned companies , joint - ventures and privately held companies are to be given incentives
to allow their workers to take off at noon on Friday before coming back to the office on Monday . Hong Kong ( edit ) In Hong Kong , a typical working week for
local enterprises begins on Monday and ends at 1pm on Saturday , although most employees have alternate Saturdays off . After the introduction of the five - day
working week for the majority of government departments in 2006 , most multinational enterprises and large local companies followed suit , extended the working
day from 9am to 6pm so as to adopt a five - day work week . Despite the aforementioned official hours , many employees work overtime , and in the case of the
financial industry in particular , working 12 - hour days on a chronic basis is not uncommon . Most commercial establishments in the retail sector such as
restaurants , shops and cinemas , as well as public venues such as museums and libraries are open on Saturdays , Sundays and most public holidays .
</item 13>

<item 14>
Workweek and weekend
In Ancient Rome , every eight days there was a nundinae . It was a market day , during which children were exempted from school and plebs ceased from work in
the field and came to the city to sell the produce of their labor or practice religious rites. . The French Revolutionary Calendar had ten - day weeks ( called
décades ) and allowed décadi , one out of the ten days , as a leisure day . In cultures with a four - day week , the three Sabbaths derives from the culture 's
main religious tradition : Friday ( Muslim ) , Saturday ( Jewish ) , and Sunday ( Christian ) . The present - day concept of the relatively longer ' week - end
' first arose in the industrial north of Britain in the early part of nineteenth century and was originally a voluntary arrangement between factory owners and
workers allowing Saturday afternoon off from 2pm in agreement that staff would be available for work sober and refreshed on Monday morning . The Oxford English
Dictionary traces the first use of the term weekend to the British magazine Notes and Queries in 1879 .
</item 14>

<item 15>
Workweek and weekend
Vietnam ( edit ) Vietnam has a standard 48 - hour six - day workweek . Monday to Friday are full workdays and Saturday is a partial day . Work typically begins
at 8 : 00 AM and lasts until 5 : 00 PM from Monday to Friday and until 12 : 00 PM on Saturdays . This includes a one - hour lunch break . Government offices and
banks follow a five - day workweek from Monday to Friday ... See also ( edit ) Organized labour portal Feria Labour and employment law Long weekend Business day
Calendar day Days of the week Shopping hours Saint Monday ( precursor of modern weekend ) TGIF Waiting for the Weekend Working time -- how much time people
spend working in a day , week , or year Work -- life balance References ( edit ) ^ Jump up to : http://www.etymonline.com/index.php?term=weekend ^ Jump up to :
Waiting for the Weekend , Witold Rybzinski , 1991 Jump up ^ Eviatar Zerubavel ( 1989 - 03 - 15 ) . The Seven Day Circle : The History and Meaning of the Week .
University of Chicago Press .
</item 15>

<item 16>
Workweek and weekend
Singapore ( edit ) In Singapore the common working week is 5 - day work week , which runs from Monday to Friday beginning 8 : 30 a.m. and end at 5 p.m. -- 6
p.m. Some companies work a half day on Saturdays . Shops , supermarkets and malls are open seven days a week and on most public holidays . South Africa ( edit )
In South Africa the working week traditionally was Monday to Friday with a half - day on Saturday and Sunday a public holiday . However , since 2013 there have
been changes to the working week concept based on more than one variation . The week can be 5 days of work , or more . The maximum number of hours someone can
work in a week remains 45 . Thailand ( edit ) In Thailand the working week is Monday to Saturday for a maximum of 44 to 48 hours per week ( Saturday can be a
half or full day ) . However , government offices and some private companies have modernised through enacting the American and European standard of working
Monday through Friday . Currently , 50 % of the luxury beach resorts in Phuket have a five - day working week .
</item 16>

<item 17>
Workweek and weekend
Most countries have adopted a two - day weekend , however , the days of the weekend differ according to religious tradition , i.e. either Thursday -- Friday ,
Friday -- Saturday , or Saturday -- Sunday , with the previous evening post-work often considered part of the weekend . Proposals have continued to be put
forward for further reductions in the number of days or hours worked per week , on the basis of predicted social and economic benefits . Contents ( hide ) 1
History 2 Length 3 Around the world 3.1 Australia 3.2 Brazil 3.3 Chile 3.4 China 3.4. 1 Hong Kong 3.5 Colombia 3.6 European Union members 3.6. 1 Austria 3.6. 2
Belgium 3.6. 3 Bulgaria 3.6. 4 Croatia 3.6. 5 Czech Republic 3.6. 6 Denmark 3.6. 7 Estonia 3.6. 8 Finland 3.6. 9 France 3.6. 10 Greece 3.6. 11 Hungary 3.6. 12
Ireland 3.6.
</item 17>

<item 18>
Workweek and weekend
In 1908 , the first five - day workweek in the United States was instituted by a New England cotton mill so that Jewish workers would not have to work on the
Sabbath from sundown Friday to sundown Saturday . In 1926 , Henry Ford began shutting down his automotive factories for all of Saturday and Sunday . In 1929 ,
the Amalgamated Clothing Workers of America Union was the first union to demand a five - day workweek and receive it . After that , the rest of the United
States slowly followed , but it was not until 1940 , when a provision of the 1938 Fair Labor Standards Act mandating a maximum 40 - hour workweek went into
effect , that the two - day weekend was adopted nationwide . Over the succeeding decades , particularly in the 1940s , 1950s , and 1960s , an increasing number
of countries adopted either a Friday -- Saturday or Saturday -- Sunday weekend to harmonize with international markets .
</item 18>

<item 19>
Workweek and weekend
Retrieved 18 October 2016 . Jump up ^ Stuart , H. ( January 7 , 2012 ) `` Cut the working week to a maximum of 20 hours , urge top economists '' Archived
November 20 , 2012 , at the Wayback Machine . The Guardian Jump up ^ Schachter , H. ( February 10 , 2012 ) `` Save the world with a 3 - day work week ''
Archived May 5 , 2016 , at the Wayback Machine . Globe and Mail Jump up ^ Baker , D. ( January 27 , 2009 ) `` Pass the stimulus -- then help shorten the work
week '' Archived March 4 , 2016 , at the Wayback Machine . New York Daily News Jump up ^ Abate , T. ( July 11 , 2010 ) `` Get to Work : Want more jobs ? Shorten
the workweek '' Archived July 12 , 2010 , at the Wayback Machine .
</item 19>

<item 20>
Workweek and weekend
1 Soviet Union 3.17 Singapore 3.18 South Africa 3.19 Thailand 3.20 United States 3.21 Vietnam 4 See also 5 References History ( edit ) Part of a series on
Organised labour Labour movement ( show ) Timeline New Unionism Proletariat Social Movement Unionism Socialism Syndicalism Anarcho - syndicalism Labour rights (
hide ) Child labour Eight - hour day Five - day work week Annual leave Collective bargaining Minimum wage Occupational safety and health Trade unions ( show )
Trade unions by country Trade union federations International comparisons ITUC IWA WFTU Strike action ( show ) Chronological list of strikes General strike
Secondary action Sitdown strike Work - to - rule Labour parties ( show ) Australian British Dutch Irish Israeli New Zealand Norwegian List of Labour parties
Academic disciplines ( show ) Industrial relations Labour economics Labour history Labour law This section needs expansion . You can help by adding to it . (
September 2013 ) A continuous seven - day cycle that runs throughout history paying no attention whatsoever to the phases of the moon , having a fixed day of
rest , was probably first practiced in Judaism , dated to the 6th century BC at the latest .
</item 20>
=== END ITEM id=fea9f790fdaef0dc ===

=== ITEM id=b500f85ed24f21e2 ===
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
The Gateway Solo was the first notebook introduced with a Pentium processor and a CD - ROM . Also featuring a removable hard disk drive and floppy drive , the
Solo was the first three - spindle ( optical , floppy , and hard disk drive ) notebook computer , and was extremely successful within the consumer segment of
the market . In roughly the same time period the Dell Latitude , Toshiba Satellite , and IBM ThinkPad were reaching great success with Pentium - based two -
spindle ( hard disk and floppy disk drive ) systems directed toward the corporate market . Improved technology ( edit ) A 1997 Micron laptop Early laptop
displays were so primitive that PC Magazine in 1986 published an article discussing them with the headline `` Is It On Yet ? '' . It said of the accompanying
montage of nine portable computers , `` Pictured at the right are two screens and seven elongated smudges '' . The article stated that `` LCD screens still look
to many observers like Etch - a-Sketch toys , or gray chalk on a dirty blackboard '' , and predicted that until displays improved , `` laptops will continue to
be a niche rather than a mainstream direction '' .
</item 1>

<item 2>
History of laptops
WikiProject History of Science may be able to help recruit an expert . ( November 2008 ) ( Learn how and when to remove this template message ) Alan Kay with
his 1972 `` Dynabook '' prototype ( photo : 5 November 2008 in Mountain View , California ) History of computing Hardware Hardware before 1960 Hardware 1960s to
present Software Software Unix Free software and open - source software Computer science Artificial intelligence Compiler construction Computer science
Operating systems Programming languages Prominent pioneers Software engineering Modern concepts General - purpose CPUs Graphical user interface Internet Laptops
Personal computers Video games World Wide Web By country Bulgaria Poland Romania Soviet Bloc Soviet Union Yugoslavia Timeline of computing before 1950 1950 --
1979 1980 -- 1989 1990 -- 1999 2000 -- 2009 2010 -- 2019 more timelines ... The history of laptops describes the efforts in the 1970 s and 1980 s to build small
, portable personal computers that combine the components , inputs , outputs and capabilities of a desktop computer in a small chassis .
</item 2>

<item 3>
History of laptops
The flip - up LCD display 's resolution was 640x200 pixels . Bondwell 2 also included MicroPro 's complete line of CP / M software , including WordStar . The
Bondwell 2 was capable of displaying bitmapped graphics . The price of the Bondwell 2 was listed at $995 . Compaq portable ( edit ) The Compaq Portable was the
first portable computer created in 1982 which one of the first 100 % IBM PC compatible systems . The first shipment was in March 1983 and was priced at $2,995 .
The Compaq Portable folded up into a luggable case the size of a portable sewing machine . The third model of this development , Compaq Portable II , featured
high resolution graphics on its tube display . It was the first portable computer ready to be used on the shop floor , and for CAD and diagram display . It
established Compaq as a major brand on the market . Epson HX - 20 ( edit ) Epson HX - 20 ( 1981 ) Epson L3s ( ~ 1990 ? )
</item 3>

<item 4>
History of laptops
Another significant machine announced in 1981 , although first sold widely in 1983 , was the Epson HX - 20 . A simple handheld computer , it featured a full -
transit 68 - key keyboard , rechargeable nickel - cadmium batteries , a small ( 120 × 32 - pixel ) dot - matrix LCD with 4 lines of text , 20 characters per
line text mode , a 24 column dot matrix printer , a Microsoft BASIC interpreter , and 16 KB of RAM ( expandable to 32 KB ) . Through at least the late 1980s
Epson continued to release laptops such as the L3s . GRiD Compass ( edit ) Main article : Grid Compass The first laptop in the modern form was the Grid Compass
1101 , designed by Bill Moggridge in 1979 -- 80 , and released in 1983 . Enclosed in a magnesium case , it introduced the now familiar clamshell design , in
which the flat display folded shut against the keyboard . The computer could be run from batteries , and was equipped with a 320 × 200 - pixel
electroluminescent display and 384 kilobyte bubble memory .
</item 4>

<item 5>
History of laptops
The computer company was a failure and did not last for very long . Although it was large and heavy compared to today 's laptops , with a tiny 5 '' CRT monitor
, it had a near - revolutionary impact on business , as professionals were able to take their computer and data with them for the first time . This and other ``
luggables '' were inspired by what was probably the first portable computer , the Xerox NoteTaker . The Osborne was about the size of a portable sewing machine
, and could be carried on commercial aircraft . The Osborne 1 weighed close to 11 kg and was priced at $1795 . Bondwell 2 ( edit ) Although it was n't released
until 1985 , well after the decline of CP / M as a major operating system , the Bondwell 2 is one of only a handful of CP / M laptops . It used a Z - 80 CPU
running at 4 MHz , had 64 KBs of RAM , and a 3.5 '' floppy disk drive built in , which was unusual for CP / M laptops . The flip - up LCD display 's resolution
was 640x200 pixels .
</item 5>

<item 6>
History of laptops
It was not IBM - compatible , and its high price ( US $ 8,000 -- 10,000 ) limited it to specialized applications . However , it was used heavily by the U.S.
military , and by NASA on the Space Shuttle during the 1980s . The GRiD 's manufacturer subsequently earned significant returns on its patent rights as its
innovations became commonplace . GRiD Systems Corp. was later bought by the Tandy ( now RadioShack ) Corporation . Dulmont Magnum / Kookaburra ( edit ) Main
article : Dulmont Magnum Another contender for the first true laptop was the Dulmont Magnum , designed Barry Wilkinson and Terry Crews Engineering Manager at
Dulmison in 1982 and released in Australia in 1983 It included an 80 × 8 display in a lid that closed against the keyboard . It was based on the MS - DOS
operating system and applications stored in ROM ( A :) and also supported removable modules in expansion slots ( B : and C :) that could be custom programmed
EPROM or standard word processing and spreadsheet applications .
</item 6>

<item 7>
History of laptops
Retrieved 11 August 2015 . Jump up ^ See TRS - 80 Model 100 / 102 at old-computers.com Jump up ^ `` Commodore SX - 64 Portable '' . Retrieved 11 August 2015 .
Jump up ^ `` Commodore SX - 64 portable computer '' . Retrieved 11 August 2015 . Jump up ^ `` World 's First Laptop PC '' . Toshiba Science Museum . Retrieved
21 May 2017 . Jump up ^ `` Business Desktops / Calcs '' . HP Computer Museum . Retrieved 7 April 2014 . Jump up ^ Lewis , Peter H. ( 23 October 1988 ) . `` THE
EXECUTIVE COMPUTER ; Compaq Finally Makes a Laptop '' . The New York Times . Jump up ^ Somerson , Paul ( July 1986 ) . `` Is It On Yet ? '' . PC . pp. 122 --
123 . Retrieved 9 January 2015 . Jump up ^ `` IBM Power Systems archived white papers '' . Retrieved 11 August 2015 .
</item 7>

<item 8>
History of laptops
IBM PC Convertible ( edit ) Also among the first commercial IBM - compatible laptops was the IBM PC Convertible , introduced in 1986 . It had a CGA - compatible
LCD and 2 floppy drives . It weighed 13 pounds ( 5.9 kg ) . Toshiba T1100 , T1000 , and T1200 ( edit ) Toshiba launched the Toshiba T1100 in 1985 , and has
subsequently described it as `` the world 's first mass - market laptop computer '' . It did not have a hard drive , and ran entirely from floppy disks . The
CPU was a 4.77 MHz Intel 80C88 , a variation of the popular Intel 8088 , and the display was a monochrome , text - only 640x200 LCD . It was followed in 1987 by
the T1000 and T1200 . Although limited floppy - based DOS machines , with the operating system stored in ROM , the Toshiba models were small and light enough to
be carried in a backpack , and could be run from lead - acid batteries .
</item 8>

<item 9>
History of laptops
It was manufactured by Tadpole Technology ( now Tadpole Computer ) , who also manufactured laptops based on SPARC and Alpha microprocessors , the SPARCbook and
ALPHAbook lines , respectively . Windows 95 operating system ( edit ) The summer of 1995 was a significant turning point in the history of notebook computing .
In August of that year Microsoft introduced Windows 95 . It was the first time that Microsoft had implemented the advanced power management specification with
control in the operating system . Prior to this point each brand used custom BIOS , drivers and in some cases , ASICs , to optimize the battery life of its
machines . This move by Microsoft was controversial in the eyes of notebook designers because it greatly reduced their ability to innovate ; however , it did
serve its role in simplifying and stabilizing certain aspects of notebook design . Intel Pentium processor ( edit ) Windows 95 also ushered in the importance of
the CD - ROM drive in mobile computing , and initiated the shift to the Intel Pentium processor as the base platform for notebooks . The Gateway Solo was the
first notebook introduced with a Pentium processor and a CD - ROM .
</item 9>

<item 10>
Graph query row:
path_nodes: [{'date': None, 'labels': ['__KGBuilder__', '__Entity__', 'Person'], 'name': 'Bill Moggridge'}, {'date': 'released in 1983', 'labels':
['__KGBuilder__', '__Entity__', 'Work'], 'name': 'Grid Compass 1101'}]
path_relationships: [{'properties': {}, 'type': 'CREATED'}]
</item 10>

<item 11>
History of laptops
They also introduced the now - standard `` resume '' feature to DOS - based machines : the computer could be paused between sessions without having to be
restarted each time . U.S. Air Force ( edit ) The first laptops successful on a large scale came in large part due to a Request For Proposal ( RFP ) by the U.S.
Air Force in 1987 . This contract would eventually lead to the purchase of over 200,000 laptops . Competition to supply this contract was fiercely contested and
the major PC companies of the time ; IBM Corporation , To shins , Compaq , NEC , and Zenith Data Systems ( ZDS ) , rushed to develop laptops in an attempt to
win this deal . ZDS , which had earlier won a landmark deal with the IRS for its Z - 171 , was awarded this contract for its SupersPort series . The SupersPort
series was originally launched with an Intel 8086 processor , dual floppy disk drives , a backlit , blue and white STN LCD screen , and a NiCd battery pack .
Later models featured an Intel 80286 processor and a 20 MB hard disk drive .
</item 11>

<item 12>
History of laptops
Commodore SX - 64 ( edit ) The Commodore SX - 64 , also known as the Executive 64 , or VIC - 64 in Europe , was a portable , briefcase or suitcase - size ``
luggable '' version of the popular Commodore 64 home computer , and was the first full - color portable computer . The SX - 64 featured a built - in five - inch
composite monitor and a built - in 1541 floppy drive . It weighed 20 pounds . The machine was carried by its sturdy handle , which doubled as an adjustable
stand . It was announced in January 1983 and released a year later , at $995 USD . Kaypro 2000 ( edit ) Possibly the first commercial IBM - compatible laptop
was the Kaypro 2000 , introduced in 1985 . With its brushed aluminum clamshell case , it was remarkably similar in design to modern laptops . It featured a 25
line by 80 character LCD , a detachable keyboard , and a pop - up 90 mm ( 3.5 - inch ) floppy drive .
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
Later models featured an Intel 80286 processor and a 20 MB hard disk drive . On the strength of this deal , ZDS became the world 's largest laptop supplier in
1987 and 1988 . ZDS partnered with Tottori Sanyo in the design and manufacturing of these laptops . This relationship is notable because it was the first deal
between a major brand and an Asian original equipment manufacturer . Hewlett - packard Vectra portable CS ( edit ) In 1987 , HP released a portable version of
their Vectra CS computer . It had the classic laptop configuration ( keyboard and monitor closes up clam - shell style in order to carry ) , however , it was
very heavy and fairly large . It had a full - size keyboard ( with separate numeric keypad ) and a large amber LCD screen . While it was offered with dual 3.5 -
inch floppy disk drives , the most common configuration was a 20 MB hard drive and a single floppy drive . It was one of the first machines with a 1.44 MB
density 3.5 - inch disk drive .
</item 14>

<item 15>
History of laptops
In the absence of a true Apple laptop , several compatible machines such as the Outbound Laptop were available for Mac users ; however , for copyright reasons ,
the user had to supply a set of Mac ROMs , which usually meant having to buy a new or used Macintosh as well . PowerBook ( edit ) The Apple PowerBook series ,
introduced in October 1991 , pioneered changes that are now de facto standards on laptops , such as room for a palm rest , and the inclusion of a pointing
device ( a trackball ) . The following year , IBM released its ThinkPad 700C , featuring a similar design ( though with a distinctive red TrackPoint pointing
device ) . Later PowerBooks featured optional color displays ( PowerBook 165c , 1993 ) , and first true touchpad ( PowerBook 500 series , 1994 ) , first 16 -
bit stereo audio , and first built - in Ethernet network adapter ( PowerBook 500 , 1994 ) . IBM RS / 6000 N40 ( edit ) In 1994 , IBM released the RS / 6000 N40
laptop based on a PowerPC microprocessor running the AIX operating system , a variant of UNIX .
</item 15>

<item 16>
History of laptops
Both had LCDs , and could connect to optional external printers . The Dulmont Magnum , launched internationally in 1984 , was an Australian portable similar in
layout to the Gavilan , which used the Intel 80186 processor . Kyotronic 85 ( edit ) The year 1983 also saw the launch of what was probably the biggest -
selling early laptop , the Kyocera Kyotronic 85 . Owing much to the design of the previous Epson HX - 20 , and although at first a slow seller in Japan , it was
quickly licensed by Tandy Corporation , Olivetti , and NEC , who recognised its potential and marketed it respectively as the TRS - 80 Model 100 line ( or Tandy
100 ) , Olivetti M - 10 , and NEC PC - 8201 . The machines ran on standard AA batteries . The Tandy 's built - in programs , including a BASIC interpreter , a
text editor , and a terminal program , were supplied by Microsoft , and was written in part by Bill Gates himself .
</item 16>

<item 17>
History of laptops
The computer was not a clamshell , but provided a tiltable 8 line × 40 - character LCD screen above a full - travel keyboard . With its internal modem , it was
a highly portable communications terminal . Due to its portability , good battery life ( and ease of replacement ) , reliability ( it had no moving parts ) ,
and low price ( as little as US $300 ) , the model was highly regarded , becoming a favorite among journalists . It weighed less than 2 kg with dimensions of 30
× 21.5 × 4.5 centimeters ( 12 × 81⁄2 × 13⁄4 in ) . Initial specifications included 8 kilobytes of RAM ( expandable to 24 KB ) and a 3 MHz processor . The
machine was in fact about the size of a paper notebook , but the term had yet to come into use and it was generally described as a `` portable '' computer .
</item 17>

<item 18>
History of laptops
Cambridge Z88 ( edit ) Another notable computer was the Cambridge Z88 , designed by Clive Sinclair , introduced in 1988 . About the size of an A4 sheet of paper
as well , it ran on standard batteries , and contained basic spreadsheet , word processing , and communications programs . It anticipated the future
miniaturization of the portable computer , and as a ROM - based machine with a small display , can -- like the TRS - 80 Model 100 -- also be seen as a
forerunner of the personal digital assistant . Compaq SLT / 286 ( edit ) By the end of the 1980s , laptop computers were becoming popular among business people
. The COMPAQ SLT / 286 debuted in October 1988 , being the first battery - powered laptop to support an internal hard disk drive and a VGA compatible LCD screen
. It weighed 14 lbs . NEC Ultralite ( edit ) Main article : NEC UltraLite The NEC UltraLite , released in mid-1989 , was perhaps the first `` notebook ''
computer , weighing just 2 kg ( 4.4 lbs ) .
</item 18>

<item 19>
History of laptops
In lieu of a floppy or hard drive , it contained a 2 megabyte RAM drive , but this reduced its utility as well as its size . Although portable computers with
clamshell LCD screens already existed before it , the Ultralite was the first computer in a notebook form - factor . It was significantly smaller than all
portable computers that came before it . People can actually carry - it like a notebook and fold its clamshell LCD like a book cover over the rest of its body .
Apple ( edit ) Macintosh portable ( edit ) The Macintosh Portable , Apple 's first attempt at a battery - powered computer The first Apple Computer machine
designed to be used on the go was the 1989 Macintosh Portable ( although an LCD screen had been an option for the transportable Apple IIc in 1984 ) . Unlike the
Compaq LTE laptop released earlier in the year the Macintosh Portable was actually a `` luggable '' not a laptop , but the Mac Portable was praised for its
clear active matrix display and long battery life , but was a poor seller due to its bulk .
</item 19>

<item 20>
History of laptops
Before laptop / notebook computers were technically feasible , similar ideas had been proposed , most notably Alan Kay 's Dynabook concept , developed at Xerox
PARC in the early 1970 s . One of the first reasonably portable computers was the Xerox NoteTaker , again developed at Xerox PARC , in 1976 . However , only 10
prototypes were built . Contents ( hide ) 1 Portal R2E CCMC 2 Osborne 1 3 Bondwell 2 4 Compaq Portable 5 Epson HX - 20 6 Grid Compass 7 Dulmont Magnum /
Kookaburra 8 Ampere 9 Tandy Model 100 10 Sharp and Gavilan 11 Kyotronic 85 12 Commodore SX - 64 13 Kaypro 2000 14 IBM PC Convertible 15 Toshiba T1100 , T1000 ,
and T1200 16 US Air Force 17 Hewlett - Packard Vectra Portable CS 18 Cambridge Z88 19 Compaq SLT / 286 20 NEC UltraLite 21 Apple 21.1 Macintosh Portable 21.
</item 20>
=== END ITEM id=b500f85ed24f21e2 ===

=== ITEM id=2cd683d34e87e638 ===
Gold sentences and facts:
Sentence 0: On the Origin of Species ( or more completely , On the Origin of Species by Means of Natural Selection , or the Preservation of Favoured Races in the Struggle for Life ) , published on 24 November 1859 , is a work of scientific literature by Charles Darwin which is considered to be the foundation of evolutionary biology . Darwin 's book introduced the scientific theory that populations evolve over the course of generations through a process of natural selection . It presented a body of evidence that the diversity of life arose by common descent through a branching pattern of evolution . Darwin included evidence that he had gathered on the Beagle expedition in the 1830s and his subsequent findings from research , correspondence , and experimentation .
  Fact 0.0: The full title of On the Origin of Species is On the Origin of Species by Means of Natural Selection, or the Preservation of Favoured Races in the Struggle for Life.
  Fact 0.1: On the Origin of Species was published on 24 November 1859.
  Fact 0.2: On the Origin of Species is a work of scientific literature by Charles Darwin.
  Fact 0.3: On the Origin of Species is considered to be the foundation of evolutionary biology.
  Fact 0.4: Charles Darwin's book On the Origin of Species introduced the scientific theory that populations evolve over the course of generations.
  Fact 0.5: The scientific theory in On the Origin of Species holds that populations evolve through a process of natural selection.
  Fact 0.6: On the Origin of Species presented a body of evidence.
  Fact 0.7: The evidence in On the Origin of Species holds that the diversity of life arose by common descent.
  Fact 0.8: The evidence in On the Origin of Species holds that this common descent follows a branching pattern of evolution.
  Fact 0.9: Charles Darwin included evidence he had gathered on the Beagle expedition in the 1830s in On the Origin of Species.
  Fact 0.10: Charles Darwin included his subsequent findings from research in On the Origin of Species.
  Fact 0.11: Charles Darwin included his subsequent findings from correspondence in On the Origin of Species.
  Fact 0.12: Charles Darwin included his subsequent findings from experimentation in On the Origin of Species.
Sentence 1: On the Origin of Species The title page of the 1859 edition of On the Origin of Species Author Charles Darwin Country United Kingdom of Great Britain and Ireland Language English Subject Natural selection Evolutionary biology Published 24 November 1859 ( John Murray ) Media type Print ( Hardback ) Pages 502 OCLC 352242 Preceded by On the Tendency of Species to form Varieties ; and on the Perpetuation of Varieties and Species by Natural Means of Selection Followed by Fertilisation of Orchids
  Fact 1.0: On the Origin of Species has the author Charles Darwin.
  Fact 1.1: On the Origin of Species has the country United Kingdom of Great Britain and Ireland.
  Fact 1.2: On the Origin of Species is written in English.
  Fact 1.3: On the Origin of Species has the subject natural selection.
  Fact 1.4: On the Origin of Species has the subject evolutionary biology.
  Fact 1.5: On the Origin of Species was published on 24 November 1859 by John Murray.
  Fact 1.6: The title page of the 1859 edition of On the Origin of Species is shown.
  Fact 1.7: The media type of On the Origin of Species is print (hardback).
  Fact 1.8: On the Origin of Species has 502 pages.
  Fact 1.9: On the Origin of Species has OCLC number 352242.
  Fact 1.10: On the Origin of Species was preceded by On the Tendency of Species to form Varieties; and on the Perpetuation of Varieties and Species by Natural Means of Selection.
  Fact 1.11: On the Origin of Species was followed by Fertilisation of Orchids.

Retrieved items:
<item 1>
On the Origin of Species
Wikisource has original text related to this article : On the Origin of Species Library resources about On the origin of species Online books Resources in your
library Resources in other libraries The Complete Works of Charles Darwin Online : Table of contents , bibliography of On the Origin of Species -- links to text
and images of all six British editions of The Origin of Species , the 6th edition with additions and corrections ( final text ) , the first American edition ,
and translations into Danish , Dutch , French , German , Polish , Russian and Spanish . Online Variorum , showing every change between the six British editions
. On the Origin of Species on In Our Time at the BBC . On the Origin of Species , full text with embedded audio . Victorian Science Texts Darwin Correspondence
Project Home Page , University Library , Cambridge . On the Origin of Species eBook provided by Project Gutenberg View online at the Biodiversity Heritage
Library On the Origin of Species 1860 American edition , D Appleton and Company , New York , with front insert by H.E. Barker , Lincolniana .
</item 1>

<item 2>
On the Origin of Species
2006.0171 , retrieved 5 January 2009 van Wyhe , John ( 2008 ) , Darwin : The Story of the Man and His Theories of Evolution , London : Andre Deutsch , ISBN 0 -
233 - 00251 - 0 van Wyhe , John ( 2009 ) , Charles Darwin : Gentleman Naturalist : A Biographical Sketch , The Complete Works of Charles Darwin Online ,
retrieved 6 June 2009 Further reading ( edit ) Browne , Janet ( 2007 ) , Darwin 's Origin of Species : A Biography , Grove Press , ISBN 978 - 0 - 87113 - 953 -
5 Malthus , Thomas Robert ( 1826 ) , An Essay on the Principle of Population : A View of its Past and Present Effects on Human Happiness ; with an Inquiry into
Our Prospects Respecting the Future Removal or Mitigation of the Evils which It Occasions , 1 ( 6th ed . ) , London : John Murray , retrieved 13 November 2017 (
Vol. 2 ) Reznick , David N.
</item 2>

<item 3>
On the Origin of Species
On the Origin of species - wikipedia On the Origin of species Jump to : navigation , search `` Origin of Species '' redirects here . For other uses , see Origin
of Species ( disambiguation ) . On the Origin of Species The title page of the 1859 edition of On the Origin of Species Author Charles Darwin Country United
Kingdom of Great Britain and Ireland Language English Subject Natural selection Evolutionary biology Published 24 November 1859 ( John Murray ) Media type Print
( Hardback ) Pages 502 OCLC 352242 Preceded by On the Tendency of Species to form Varieties ; and on the Perpetuation of Varieties and Species by Natural Means
of Selection Followed by Fertilisation of Orchids Part of a series on Evolutionary biology Key topics ( show ) Introduction to evolution Common descent Evidence
of common descent Processes and outcomes ( show ) Population genetics Variation Diversity Mutation Natural selection Adaptation Polymorphism Genetic drift Gene
flow Speciation Adaptive radiation Co-operation Coevolution Divergence Convergence Parallel evolution Extinction Natural history ( show ) Origin of life History
of life Timeline of evolution Human evolution Phylogeny Biodiversity Biogeography Classification Evolutionary taxonomy Cladistics Transitional fossil Extinction
event History
</item 3>

<item 4>
On the Origin of Species
Published anonymously . Huxley , Thomas ( 1863 ) , Six Lectures to Working Men `` On Our Knowledge of the Causes of the Phenomena of Organic Nature '' (
Republished in Volume II of his Collected Essays , Darwiniana ) , retrieved 15 December 2006 Keynes , Richard , ed. ( 2000 ) , Charles Darwin 's Zoology Notes &
Specimen Lists from HMS Beagle , Cambridge University Press , ISBN 0 - 521 - 67350 - X Kreeft , Peter ( 2001 ) , Catholic Christianity , San Francisco :
Ignatius Press , ISBN 0 - 89870 - 798 - 6 Larson , Edward J. ( 2004 ) , Evolution : The Remarkable History of a Scientific Theory , New York : Modern Library ,
ISBN 0 - 8129 - 6849 - 2 Leifchild ( 1859 ) , `` Review of ' Origin ' '' , Athenaeum ( No. 1673 , 19 November 1859 ) , retrieved 22 November 2008 Lucas , John
R.
</item 4>

<item 5>
Darwin began collecting notes on human origins around 1837–38, after concluding that species change and that humans must follow the same law. He initially
intended not to publish, fearing he would increase prejudice against his views. Although *On the Origin of Species* did not discuss any species’ ancestry, he
added that it would shed light on human origins and history, to avoid accusations of concealing his beliefs. *The Descent of Man* appeared in February 1871.
</item 5>

<item 6>
On the Origin of Species
The theory explains the diversity of living organisms and their adaptation to the environment . It makes sense of the geologic record , biogeography , parallels
in embryonic development , biological homologies , vestigiality , cladistics , phylogenetics and other fields , with unrivalled explanatory power ; it has also
become essential to applied sciences such as medicine and agriculture . Despite the scientific consensus , a religion - based political controversy has
developed over how evolution is taught in schools , especially in the United States . Interest in Darwin 's writings continues , and scholars have generated an
extensive literature , the Darwin Industry , about his life and work . The text of Origin itself has been subject to much analysis including a variorum ,
detailing the changes made in every edition , first published in 1959 , and a concordance , an exhaustive external index published in 1981 . Worldwide
commemorations of the 150th anniversary of the publication of On the Origin of Species and the bicentenary of Darwin 's birth were scheduled for 2009 . They
celebrated the ideas which `` over the last 150 years have revolutionised our understanding of nature and our place within it '' .
</item 6>

<item 7>
On the Origin of Species
a Molecular Disease '' Fred Sanger Max Perutz John Kendrew Sydney Brenner Joshua Lederberg Walter Gilbert Kary Mullis Emmanuelle Charpentier Jennifer Doudna
Ecology Rachel Carson Frederic Clements Charles Elton Henry Gleason Arthur Tansley Eugenius Warming Ethology Niko Tinbergen Karl von Frisch Konrad Lorenz Frans
de Waal Jane Goodall Ivan Pavlov Related History of science Philosophy of biology Teleology Ethnobotany Eugenics History of the creation - evolution controversy
Human Genome Project Humboldtian science Natural history Natural philosophy Natural theology Relationship between religion and science Timeline of biology and
organic chemistry Category Commons Portal Evolutionary biology portal VIAF : 313683363 LCCN : n81105854 GND : 4303201 - 1 SELIBR : 261642 SUDOC : 031705685 BNF
: cb122870840 ( data ) NDL : 00627375 BNE : XX2039885 Retrieved from `` https://en.wikipedia.org/w/index.php?title=On_the_Origin_of_Species&oldid=836566097 ''
Categories : 1859 books 1859 in science Books about evolution
</item 7>

<item 8>
The references include *On the Origin of Species* (PMC 34368; PMID 10860955), plus works on evolutionary thought and its publication: James A. Secord’s
*Victorian Sensation* (2000), Elliott Sober’s *Did Darwin Write the Origin Backwards?* (2011), Herbert Spencer’s *The Principles of Biology*, Vol. 1 (1864), and
John van Wyhe’s 2007 article questioning whether Darwin delayed publishing his theory.
</item 8>

<item 9>
On the Origin of Species
His 1846 estimate that writing his `` big book '' would take five years proved optimistic . Events leading to publication : `` big book '' manuscript ( edit ) A
photograph of Alfred Russel Wallace ( 1823 -- 1913 ) taken in Singapore in 1862 An 1855 paper on the `` introduction '' of species , written by Alfred Russel
Wallace , claimed that patterns in the geographical distribution of living and fossil species could be explained if every new species always came into existence
near an already existing , closely related species . Charles Lyell recognised the implications of Wallace 's paper and its possible connection to Darwin 's work
, although Darwin did not , and in a letter written on 1 -- 2 May 1856 Lyell urged Darwin to publish his theory to establish priority . Darwin was torn between
the desire to set out a full and convincing account and the pressure to quickly produce a short paper . He met Lyell , and in correspondence with Joseph Dalton
Hooker affirmed that he did not want to expose his ideas to review by an editor as would have been required to publish in an academic journal .
</item 9>

<item 10>
A bibliography and overview of Darwin’s *On the Origin of Species* (published by John Murray on 24 November 1859), its development, six lifetime British
editions, translations, reception, and influence. It cites Darwin’s works, notebooks and correspondence; contemporary reviews and later biographies and
scholarship; and sources on natural selection, evolution’s scientific and social context, theology, human origins and race. It also surveys biology’s history,
major theories and discoveries, and related institutions and resources.
</item 10>

<item 11>
Charles Darwin’s *On the Origin of Species* was published in English in the United Kingdom by John Murray on 24 November 1859. A 502-page work on evolution and
evolutionary biology, it set out natural selection as a means by which species change and diversify. It followed Darwin’s earlier essay on the formation and
perpetuation of species.
</item 11>

<item 12>
On the Origin of Species
By 1977 , it had appeared in an additional 18 languages . Content ( edit ) Title pages and introduction ( edit ) John Gould 's illustration of Darwin 's rhea
was published in 1841 . The existence of two rhea species with overlapping ranges influenced Darwin . Page ii contains quotations by William Whewell and Francis
Bacon on the theology of natural laws , harmonising science and religion in accordance with Isaac Newton 's belief in a rational God who established a law -
abiding cosmos . In the second edition , Darwin added an epigraph from Joseph Butler affirming that God could work through scientific laws as much as through
miracles , in a nod to the religious concerns of his oldest friends . The Introduction establishes Darwin 's credentials as a naturalist and author , then
refers to John Herschel 's letter suggesting that the origin of species `` would be found to be a natural in contradistinction to a miraculous process '' : WHEN
on board HMS Beagle , as naturalist , I was much struck with certain facts in the distribution of the inhabitants of South America , and in the geological
relations of the present to the past inhabitants of that continent .
</item 12>

<item 13>
On the Origin of Species
Published anonymously . Murray , Andrew ( 1860 ) , `` On Mr Darwin 's Theory of the Origin of Species '' , Proceedings of the Royal Society of Edinburgh , 4 :
274 -- 291 . Owen , Richard ( 1860 ) , `` Review of Darwin 's Origin of Species '' , Edinburgh Review , 3 ( April 1860 ) : 487 -- 532 . Published anonymously .
Wilberforce , Samuel ( 1860 ) , `` ( Review of ) On the Origin of Species , by means of Natural Selection ; or the Preservation of Favoured Races in the
Struggle for Life '' , Quarterly Review , 108 ( 215 : July 1860 ) : 225 -- 264 . Published anonymously . For further reviews , see Darwin Online : Reviews &
Responses to Darwin , Darwin Online , 10 March 2009 , retrieved 18 June 2009 External links ( edit ) Wikimedia Commons has media related to The Origin of
Species .
</item 13>

<item 14>
On the Origin of Species
In a survey conducted by a group of academic booksellers , publishers and librarians in advance of Academic Book Week in the United Kingdom , On the Origin of
Species was voted the most influential academic book ever written . It was hailed as `` the supreme demonstration of why academic books matter '' and `` a book
which has changed the way we think about everything '' . See also ( edit ) Book : Evolution On the Origin of Species -- full text at Wikisource of the first
edition , 1859 The Origin of Species -- full text at Wikisource of the 6th edition , 1872 Charles Darwin bibliography History of biology History of evolutionary
thought History of speciation Modern evolutionary synthesis The Complete Works of Charles Darwin Online The Descent of Man , and Selection in Relation to Sex ,
published in 1871 ; his second major book on evolutionary theory . Transmutation of species Notes ( edit ) Jump up ^ Darwin 1859 , p. iii ^ Jump up to : Freeman
1977 ^ Jump up to : The book 's full original title was On the Origin of Species by Means of Natural Selection , or the Preservation of Favoured Races in the
Struggle for Life .
</item 14>

<item 15>
On the Origin of Species
Biodiversity Biogeography Classification Evolutionary taxonomy Cladistics Transitional fossil Extinction event History of evolutionary theory ( show ) Overview
Renaissance Before Darwin Darwin Origin of Species Before synthesis Modern synthesis Molecular evolution Evo - devo Current research History of speciation
History of paleontology ( timeline ) Fields and applications ( show ) Applications of evolution Biosocial criminology Ecological genetics Evolutionary
aesthetics Evolutionary anthropology Evolutionary computation Evolutionary ecology Evolutionary economics Evolutionary epistemology Evolutionary ethics
Evolutionary game theory Evolutionary linguistics Evolutionary medicine Evolutionary neuroscience Evolutionary physiology Evolutionary psychology Experimental
evolution Phylogenetics Paleontology Selective breeding Speciation experiments Sociobiology Systematics Universal Darwinism Social implications ( show )
Evolution as fact and theory Social effects Creation -- evolution controversy Objections to evolution Level of support Evolutionary biology portal Category Book
Related topics On the Origin of Species ( or more completely , On the Origin of Species by Means of Natural Selection , or the Preservation of Favoured Races in
the Struggle for Life ) , published on 24 November 1859 , is a work of scientific literature by Charles Darwin which is considered to be the foundation of
evolutionary biology .
</item 15>

<item 16>
On the Origin of Species
He used the term broadly , and as well as discussions of `` the several races , for instance , of the cabbage '' and `` the hereditary varieties or races of our
domestic animals and plants '' , there are three instances in the book where the phrase `` races of man '' is used , referring to races of humans . Publication
and subsequent editions ( edit ) On the Origin of Species was first published on Thursday 24 November 1859 , priced at fifteen shillings with a first printing
of 1250 copies . The book had been offered to booksellers at Murray 's autumn sale on Tuesday 22 November , and all available copies had been taken up
immediately . In total , 1,250 copies were printed but after deducting presentation and review copies , and five for Stationers ' Hall copyright , around 1,170
copies were available for sale . Significantly , 500 were taken by Mudie 's Library , ensuring that the book promptly reached a large number of subscribers to
the library .
</item 16>

<item 17>
On the Origin of Species
The second edition of 3,000 copies was quickly brought out on 7 January 1860 , and incorporated numerous corrections as well as a response to religious
objections by the addition of a new epigraph on page ii , a quotation from Charles Kingsley , and the phrase `` by the Creator '' added to the closing sentence
. During Darwin 's lifetime the book went through six editions , with cumulative changes and revisions to deal with counter-arguments raised . The third edition
came out in 1861 , with a number of sentences rewritten or added and an introductory appendix , An Historical Sketch of the Recent Progress of Opinion on the
Origin of Species , while the fourth in 1866 had further revisions . The fifth edition , published on 10 February 1869 , incorporated more changes and for the
first time included the phrase `` survival of the fittest '' , which had been coined by the philosopher Herbert Spencer in his Principles of Biology ( 1864 ) .
In January 1871 , George Jackson Mivart 's On the Genesis of Species listed detailed arguments against natural selection , and claimed it included false
metaphysics .
</item 17>

<item 18>
On the Origin of Species
Darwin made extensive revisions to the sixth edition of the Origin ( this was the first edition in which he used the word `` evolution '' which had commonly
been associated with embryological development , though all editions concluded with the word `` evolved '' ) , and added a new chapter VII , Miscellaneous
objections , to address Mivart 's arguments . The sixth edition was published by Murray on 19 February 1872 as The Origin of Species , with `` On '' dropped
from the title . Darwin had told Murray of working men in Lancashire clubbing together to buy the 5th edition at fifteen shillings and wanted it made more
widely available ; the price was halved to 7 s 6 d by printing in a smaller font . It includes a glossary compiled by W.S. Dallas . Book sales increased from 60
to 250 per month .
</item 18>

<item 19>
The material centers on Charles Darwin and *On the Origin of Species*, including digitized notes on its creation, Darwin’s life and voyage on the *Beagle*, the
theory’s development and reception, and his other major works and correspondence. It also surveys evolutionary biology’s history, concepts, evidence,
mechanisms, organisms, and philosophical alternatives.
</item 19>

<item 20>
In a survey by UK academic booksellers, publishers, and librarians, Charles Darwin’s *On the Origin of Species* was voted the most influential academic book
ever written, praised for transforming how people think. First published in 1859 as *On the Origin of Species by Means of Natural Selection*, it appeared in six
British editions. Online resources include edition texts, translations, a comparison of revisions, audio, and Darwin’s correspondence. Darwin’s later major
evolutionary work was *The Descent of
</item 20>
=== END ITEM id=2cd683d34e87e638 ===
